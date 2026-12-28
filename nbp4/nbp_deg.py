"""NBP_oc subclass with a selectable training loss (original sine / boxplus / boxplus_linear = the unused loss_new of the
original code), a configurable weights directory and a configurable initial weight w_r of the redundant checks. The decoder
itself (node updates, forward, min-over-iterations, saving format) is the original code, loaded from train_toric_L8.py by nbp_orig.py."""
import os, torch, numpy as np
from nbp_orig import NBP_oc
from deg_loss_nbp4 import boxplus_loss, sine_loss_ref, hard_decision, select_rows


class NBP_deg(NBP_oc):
    def __init__(self, n, k, m, m1, m2, codeType, n_iterations, batch_size=1, folder_weights=None,
                 loss_kind="sine", save_dir=None, w_r=None, row_reduction="sum", rows="all"):
        assert loss_kind in ("sine", "boxplus", "boxplus_linear") and rows in ("all", "L", "H")
        assert not (loss_kind == "boxplus_linear" and rows != "all"), "boxplus_linear is the original loss_new: full row set only"
        self.loss_kind = loss_kind; self.row_reduction = row_reduction; self.rows = rows
        self._save_dir = save_dir            # None -> original behaviour (./training_results/<code>_n_k_m/)
        super().__init__(n, k, m, m1, m2, codeType, n_iterations, folder_weights=folder_weights, batch_size=batch_size)
        if w_r is not None and self.m_oc >= self.n and folder_weights is None:
            # ini_weight_as_one of the original code hard-codes w_r = 0.1 (ini_weights[1])
            for w in self.weights_cn:
                with torch.no_grad():
                    w.data[w.data == 0.1] = float(w_r)
            self.save_weights()
        # row set of the loss: 'all' = S_perp = [Gx; Gz] (original), 'L' = logical rows only, 'H' = stabilizer rows only
        self.Gx2, self.Gz2 = select_rows(self.Gx[0], self.Gz[0], self.Hx[0], self.Hz[0], rows)   # (R, n) float
        self.n_rows = (int(self.Gx2.shape[0]), int(self.Gz2.shape[0]))

    # loss dispatch (called inside the original forward: loss_array[:, i] = self.loss(Tau_all))
    def loss(self, Gamma):
        if self.loss_kind == "sine":
            if self.rows == "all":
                return super().loss(Gamma)                                    # the original implementation
            return sine_loss_ref(Gamma, self.qx, self.qz, self.qy, self.Gx2, self.Gz2).to(self.device)   # same function on the row subset
        if self.loss_kind == "boxplus_linear":
            return super().loss_new(Gamma)
        return boxplus_loss(Gamma, self.qx, self.qz, self.qy, self.Gx2, self.Gz2, reduction=self.row_reduction).to(self.device)

    # saving: the original writer with its output directory redirected
    def save_weights(self):
        if self._save_dir is None:
            return super().save_weights()
        orig = self.codeType
        # original path = "./training_results/" + codeType + "_" + n + "_" + k + "_" + m_oc + "/"
        self.codeType = os.path.join(os.path.relpath(self._save_dir, "./training_results"), orig)
        try:
            super().save_weights()
        finally:
            self.codeType = orig

    def weights_path(self):
        base = self._save_dir if self._save_dir is not None else "./training_results"
        return os.path.join(base, f"{self.codeType}_{self.n}_{self.k}_{self.m_oc}")

    # evaluation in Python (monitoring only; the reported FER comes from the C++ simulator)
    @torch.no_grad()
    def decode_eval(self, errorx, errorz, ep0):
        """Run the (weighted) BP for n_iterations without early stopping and hard-decide at the end.
        Returns syn_match (flagged=False), success (no logical error) per sample, plus the last Tau."""
        bs = errorx.shape[0]; old = self.batch_size; self.batch_size = bs
        self.errorx = errorx.to(self.device); self.errorz = errorz.to(self.device)
        self.qx = torch.zeros_like(self.errorx); self.qz = torch.zeros_like(self.errorx); self.qy = torch.zeros_like(self.errorx); self.qi = torch.ones_like(self.errorx)
        self.qx[self.errorx == 1] = 1; self.qx[self.errorz == 1] = 0
        self.qz[self.errorz == 1] = 1; self.qz[self.errorx == 1] = 0
        self.qy[self.errorz == 1] = 1; self.qy[self.errorx != self.errorz] = 0
        self.qi[self.errorx == 1] = 0; self.qi[self.errorz == 1] = 0
        self.syn = self.calculate_self_syn()
        llr = np.log(3 * (1 - ep0) / ep0)
        m_c2v = torch.zeros((bs, self.m_oc, self.n)).to(self.device)
        m_v2c, _, _ = self.variable_node_update(m_c2v, llr, self.weights_vn[0], self.weights_llr[0])
        Tau = None
        for i in range(self.n_iterations):
            m_c2v = self.check_node_update(m_v2c, self.weights_cn[i])
            m_v2c, Tau, Tau_all = self.variable_node_update(m_c2v, llr, self.weights_vn[i + 1], self.weights_llr[i + 1])
        syn_match, success = self.check_syndrome(Tau)
        self.batch_size = old
        return syn_match, success, Tau
