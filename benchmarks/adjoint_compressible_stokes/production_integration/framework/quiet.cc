/* Test-process-only exception formatting; no Simulator or numeric changes. */
#include <deal.II/base/exceptions.h>
namespace {struct Quiet {Quiet(){dealii::deal_II_exceptions::suppress_stacktrace_in_exceptions();}} quiet;}
