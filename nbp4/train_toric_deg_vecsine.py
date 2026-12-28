"""Timing only: runs the trainer train_toric_deg.py with the sine loss evaluated by the vectorized function sine_loss_ref of
deg_loss_nbp4.py. It computes the same function as the original NBP_oc.loss, which loops over the blocks of the batch in
Python; the boxplus loss is vectorized over the batch, so this arm gives the like-for-like cost of the two row functions.
Same arguments as train_toric_deg.py; use it with --loss sine."""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import nbp_deg
from deg_loss_nbp4 import sine_loss_ref
_orig = nbp_deg.NBP_deg.loss
def _loss(self, Gamma):
    if self.loss_kind == "sine":
        return sine_loss_ref(Gamma, self.qx, self.qz, self.qy, self.Gx2, self.Gz2).to(self.device)
    return _orig(self, Gamma)
nbp_deg.NBP_deg.loss = _loss
runpy.run_path(os.path.join(HERE, "train_toric_deg.py"), run_name="__main__")
