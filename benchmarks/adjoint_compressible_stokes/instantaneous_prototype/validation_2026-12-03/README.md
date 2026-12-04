# Archived v1 evidence

The full expanded duplicate was removed after matching every file against the immutable tracked archive. The original metadata index is retained.

Restore from the repository root:

```sh
cat benchmarks/adjoint_compressible_stokes/milestone_v1/validated-evidence.tar.gz.part0* > /tmp/aspect-v1-evidence.tar.gz
shasum -a 256 /tmp/aspect-v1-evidence.tar.gz
tar -xzf /tmp/aspect-v1-evidence.tar.gz -C benchmarks/adjoint_compressible_stokes/instantaneous_prototype
```

Expected SHA256: `10d334dfd45504128aa7f72c25bd716b7d99af89ec28523763024f95c8ea6b08`. Compact reports and learning-package data remain directly available.
