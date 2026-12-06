"""Small compatibility patches for torchdrug 0.2.1 (last release, 2023) on current Python, RDKit and PyTorch.
Run once after installing torchdrug: python patch_torchdrug.py. Each patch is idempotent and printed."""
import importlib.util, os, re
root = os.path.dirname(importlib.util.find_spec("torchdrug").origin)

def patch(rel, old, new):
    p = os.path.join(root, rel); s = open(p).read()
    if new in s:
        print("already patched:", rel); return
    if old not in s:
        print("pattern not found (skipped):", rel); return
    open(p, "w").write(s.replace(old, new)); print("patched:", rel)

# RDKit >= 2023 removed rdkit.Chem.Draw.mplCanvas (only used for drawing molecules)
patch("data/rdkit/draw.py", "from rdkit.Chem.Draw import mplCanvas",
      "try:\n    from rdkit.Chem.Draw import mplCanvas\nexcept ImportError:  # removed in recent RDKit; only needed for drawing molecules\n    import types\n    mplCanvas = types.SimpleNamespace(Canvas=object)")

# PyTorch >= 2.10 no longer re-exports FileBaton from torch.utils.cpp_extension
patch("patch.py", 'baton = cpp_extension.FileBaton("lock_%s" % name)',
      'from torch.utils.file_baton import FileBaton\n        baton = FileBaton("lock_%s" % name)')

# torch_cluster is only needed by protein geometry layers; make it optional so that it need not be compiled
patch("layers/geometry/function.py", "from torch_cluster import knn_graph, radius_graph",
      "try:\n    from torch_cluster import knn_graph, radius_graph\nexcept ImportError:  # optional: protein geometry only\n    knn_graph = radius_graph = None")

# newer PyTorch inserted extra_sycl_cflags into cpp_extension.load: pass arguments by keyword
patch("utils/torch.py",
      "return cpp_extension.load(self.name, self.sources, self.extra_cflags, self.extra_cuda_cflags,\n"
      "                                  self.extra_ldflags, self.extra_include_paths, self.build_directory,\n"
      "                                  self.verbose, **self.kwargs)",
      "return cpp_extension.load(self.name, self.sources, extra_cflags=self.extra_cflags,\n"
      "                                  extra_cuda_cflags=self.extra_cuda_cflags, extra_ldflags=self.extra_ldflags,\n"
      "                                  extra_include_paths=self.extra_include_paths,\n"
      "                                  build_directory=self.build_directory, verbose=self.verbose, **self.kwargs)")

# ATen/SparseTensorUtils.h moved to ATen/native/ in newer PyTorch
for h in ("layers/functional/extension/spmm.h", "layers/functional/extension/rspmm.h"):
    patch(h, "#include <ATen/SparseTensorUtils.h>",
          "#if __has_include(<ATen/SparseTensorUtils.h>)\n#include <ATen/SparseTensorUtils.h>\n#else\n#include <ATen/native/SparseTensorUtils.h>\n#endif")
