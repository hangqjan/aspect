/* Copyright (C) 2026 by the ASPECT authors. GPL version 2 or later. */
#ifndef _aspect_adjoint_observation_graph_h
#define _aspect_adjoint_observation_graph_h

#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace aspect::Adjoint::Objective
{
  /** Specialize for structured values whose dual has the same layout. */
  template <typename T>
  struct ObservationAdd
  {
    static void apply(T &a, const T &b) { a += b; }
  };

  /** One evaluation of a scalar observation. Nodes are recorded in dependency
   * order. Each pullback sees the sum of all downstream seeds exactly once.
   * Leaf callbacks write to an application-specific collector in registration
   * order, independent of the order in which the graph is traversed. */
  template <typename Collector>
  class ObservationGraph
  {
      struct Identity {};
      const std::shared_ptr<Identity> identity = std::make_shared<Identity>();

    public:
      ObservationGraph() = default;
      ObservationGraph(const ObservationGraph &) = delete;
      ObservationGraph &operator=(const ObservationGraph &) = delete;

      template <typename T>
      class Node
      {
        public:
          const T &value() const { return slot->value; }
        private:
          friend class ObservationGraph;
          struct Slot
          {
            T value;
            std::optional<T> seed;
          };
          Node(T value, const std::shared_ptr<Identity> &owner)
            : slot(std::make_shared<Slot>(Slot{std::move(value),std::nullopt})), owner(owner) {}
          void add(T seed) const
          {
            if (slot->seed)
              ObservationAdd<T>::apply(*slot->seed,seed);
            else
              slot->seed.emplace(std::move(seed));
          }
          std::shared_ptr<Slot> slot;
          std::shared_ptr<Identity> owner;
      };

      template <typename T, typename Sink>
      Node<T> input(T value, Sink sink)
      {
        if (consumed)
          throw std::logic_error("Cannot append to a completed observation graph.");
        Node<T> node(std::move(value),identity);
        leaves.emplace_back([node,sink](Collector &out)
        {
          if (node.slot->seed)
            sink(node.value(),*node.slot->seed,out);
        });
        return node;
      }

      template <typename T, typename Forward, typename Pullback>
      auto map(const Node<T> &parent, Forward forward, Pullback pullback)
      {
        check(parent);
        auto value = forward(parent.value());
        Node<decltype(value)> node(std::move(value),identity);
        operations.emplace_back([parent,node,pullback]()
        {
          if (node.slot->seed)
            parent.add(pullback(parent.value(),node.value(),*node.slot->seed));
        });
        return node;
      }

      /** Binary operation with a pullback returning the two parent seeds. */
      template <typename L, typename R, typename Forward, typename Pullback>
      auto combine(const Node<L> &left, const Node<R> &right, Forward forward, Pullback pullback)
      {
        check(left);
        check(right);
        auto value = forward(left.value(),right.value());
        Node<decltype(value)> node(std::move(value),identity);
        operations.emplace_back([left,right,node,pullback]()
        {
          if (node.slot->seed)
            {
              auto seeds = pullback(left.value(),right.value(),node.value(),*node.slot->seed);
              left.add(std::move(seeds.first));
              right.add(std::move(seeds.second));
            }
        });
        return node;
      }

      template <typename T>
      Node<T> sum(const Node<T> &left, const Node<T> &right)
      {
        return combine(left,right,[](T value,const T &b)
        {
          ObservationAdd<T>::apply(value,b);
          return value;
        },
        [](const T &,const T &,const T &,const T &q) { return std::make_pair(q,q); });
      }

      void reverse(const Node<double> &loss, Collector &out)
      {
        check(loss);
        consumed = true;
        loss.add(1.);
        for (auto op=operations.rbegin(); op!=operations.rend(); ++op)
          (*op)();
        for (const auto &leaf : leaves)
          leaf(out);
      }

    private:
      template <typename T>
      void check(const Node<T> &node) const
      {
        if (consumed || node.owner!=identity)
          throw std::logic_error("Observation node belongs to a different or completed evaluation.");
      }
      bool consumed = false;
      std::vector<std::function<void()>> operations;
      std::vector<std::function<void(Collector &)>> leaves;
  };
}
#endif
