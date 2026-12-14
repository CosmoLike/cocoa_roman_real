import torch, os, sys
import torch.nn as nn
import numpy as np
from cobaya.theory import Theory
from cobaya.theories.emul_ggl.emulator import ResTRF, ResCNN, ResMLP
from typing import Mapping, Iterable
from cobaya.typing import empty_dict, InfoDict
import h5py as h5
sys.path.append(os.path.dirname(__file__))
try:
    import torch_xla.core.xla_model as xm
    _tpu_ok = bool(xm.get_xla_supported_devices("TPU"))
except Exception:
    xm, _tpu_ok = None, False

def get_device(dev: str):
    if dev == "tpu":
        if xm is None or not _tpu_ok:
            raise RuntimeError("TPU requested but torch_xla is not available.")
        return xm.xla_device()
    return torch.device(dev)

class emul_ggl(Theory):
    renames: Mapping[str, str] = empty_dict
    extra_args: InfoDict = { }
    _must_provide: dict
    path: str

    def initialize(self):
        super().initialize()
        RT = os.environ.get("ROOTDIR")
        imax = 1
        self.eval  = [True] * imax
        for name in ("M", "info", "ord", "extrapar"):
            setattr(self, name, [None] * imax)
        for name in ("X_mean", "X_std", "Y_mean", "dv_evals", "dv_evecs", "inv_dv_evecs", "train_params", "dv_mask"):
            setattr(self, name, [None] * imax)
        self.req   = [] 
        self._nwarn_extrap = 0
        self.device = "cpu" if (d := self.extra_args.get("device")) is None else d.lower()
        self.device = (
            "cuda" if ((req := self.device) == "cuda" and torch.cuda.is_available()) 
            else "mps" if (req in ("cuda","mps") 
                        and hasattr(torch.backends, "mps") 
                        and torch.backends.mps.is_built() 
                        and torch.backends.mps.is_available()) 
            else "tpu" if (req in ("cuda","tpu") and _tpu_ok)
            else "cpu"
        )
        if self.device != req:
            print(f"Emulator ggl: requested device '{req}' is not available; "
                  f"using '{self.device}' instead", flush=True)
        self.device = get_device(self.device)

        # BASIC CHECKS BEGINS ------------------------------------------------
        _required_lists = [
            ("extra", "Emulator ggl: Missing emulator file (extra) option"),
            ("ord", "Emulator ggl: Missing ord (parameter ordering) option"),
            ("file", "Emulator ggl: Missing emulator file option"),
            ("extrapar", "Emulator ggl: Missing extrapar option"),
        ]
        for key, msg in _required_lists:
            if (tmp := self.extra_args.get(key)) is None or (len(tmp)<imax):
                raise ValueError(msg)        
            if any(self.eval[i] and 
                   (tmp[i] is None or (isinstance(tmp[i], str) and tmp[i].strip().lower()=="none")) 
                   for i in range(imax)):
                raise ValueError(msg)
        for i in range(imax):
            if not self.eval[i]:
                continue
            self.extrapar[i] = self.extra_args["extrapar"][i].copy()
            if not isinstance(self.extrapar[i], dict):
                raise ValueError('Emulator ggl: extrapar option not a dictionary')
        # BASIC CHECKS ENDS ------------------------------------------------
        
        for i in range(imax):
            self.info[i] = self.extra_args.get('extra')[i]
            # load extra stuff for
            if 'h5' in self.info[i]:
                with h5.File(self.info[i], 'r', locking=False) as f:
                    self.X_mean[i] = torch.Tensor(f['sample_mean'][:]).to(self.device)
                    self.X_std[i] = torch.Tensor(f['sample_std'][:]).to(self.device)
                    self.Y_mean[i] = torch.Tensor(f['dv_fid'][:]).to(self.device)
                    self.dv_evals[i] = torch.Tensor(f['dv_evals'][:]).to(self.device)
                    self.dv_evecs[i] = torch.Tensor(f['dv_evecs'][:]).to(self.device)
                    if 'train_params' in f:
                        self.train_params[i] = [x.decode() if isinstance(x, bytes) else str(x)
                                                for x in f['train_params'][:]]
                    if 'dv_mask' in f:
                        self.dv_mask[i] = f['dv_mask'][:].astype(bool)
                    # right here I would like to have a "trained_params" 
                    # so that we can check that ordering is correct!
                    # we can save users from a simple mistake this way
            # invert the rotation matrix so that we don't do it every time we evaluate
            #self.inv_dv_evecs[i] = torch.linalg.inv(self.dv_evecs[i])
            if self.device.type == "mps":
                A = self.dv_evecs[i].detach().to("cpu")
                inv_cpu = torch.linalg.inv(A)
                self.inv_dv_evecs[i] = inv_cpu.to(self.device)
            else:
                self.inv_dv_evecs[i] = torch.linalg.inv(self.dv_evecs[i])

            self.ord[i] = self.extra_args.get('ord')[i]
            if (self.train_params[i] is not None and
                list(self.train_params[i]) != list(self.ord[i])):
                raise ValueError(f"Emulator ggl: 'ord' does not match the parameter "
                                 f"order the emulator was trained with.\n"
                                 f"  ord          = {self.ord[i]}\n"
                                 f"  train_params = {self.train_params[i]}")

            if self.extrapar[i]['MLA'] == 'TRF':
                self.M[i] = ResTRF(input_dim = len(self.ord[i]),
                                   output_dim  = self.extrapar[i]['OUTPUT_DIM'],
                                   int_dim_res = self.extrapar[i]['INT_DIM_RES'],
                                   int_dim_trf = self.extrapar[i]['INT_DIM_TRF'],
                                   N_channels  = self.extrapar[i]['NC_TRF'])
            elif self.extrapar[i]['MLA'] == 'CNN':
                self.M[i] = ResCNN(input_dim = len(self.ord[i]),
                                   output_dim = self.extrapar[i]['OUTPUT_DIM'],
                                   int_dim = self.extrapar[i]['INT_DIM_RES'],
                                   cnn_dim = self.extrapar[i]['CNN_DIM'],
                                   kernel_size = self.extrapar[i]['KERNEL_DIM'])
            elif self.extrapar[i]['MLA'] == 'MLP':
                self.M[i] = ResMLP(input_dim = len(self.ord[i]),
                                   output_dim  = self.extrapar[i]['OUTPUT_DIM'],
                                   int_dim_res = self.extrapar[i]['INT_DIM_RES'])
            else:
                raise ValueError(f"Emulator ggl: MLA must be one of [TRF, CNN, MLP], "
                                 f"got {self.extrapar[i]['MLA']!r}")

            self.M[i] = self.M[i].to(self.device)
            self.M[i].load_state_dict(torch.load(self.extra_args.get('file')[i],map_location=self.device))
            self.M[i] = self.M[i].eval()
            self.req.extend(self.ord[i])

        self.req = list(set(self.req))
        d = {}
        for i in self.req:
            d[i] = None
        self.req = d

    def get_requirements(self):
        return self.req

    def predict_data_vector(self, X, i):
        _dtype = next(self.M[i].parameters()).dtype
        X = torch.tensor(X, dtype=_dtype, device=self.device)
        for _attr in ("X_mean", "X_std", "Y_mean", "dv_evals", "inv_dv_evecs"):
            v = getattr(self, _attr)[i]
            if v is not None and v.dtype != _dtype:
                getattr(self, _attr)[i] = v.to(dtype=_dtype)
        with torch.no_grad():
            X_norm = torch.nan_to_num((X - self.X_mean[i]) / self.X_std[i], nan=0.0)
            # X_std stores 5 sigma of the training samples, so |X_norm| > 1
            # means a parameter is more than 5 sigma away from the training
            # mean: the emulator is extrapolating. Warn (a limited number of times).
            if self._nwarn_extrap < 10 and bool(torch.any(torch.abs(X_norm) > 1)):
                self._nwarn_extrap += 1
                bad = [p for p, v in zip(self.ord[i], torch.abs(X_norm).flatten().tolist()) if v > 1]
                print(f"Emulator ggl: WARNING parameters {bad} are > 5 sigma from the "
                      f"training mean (extrapolating)", flush=True)
            M_pred = self.M[i](X_norm)
        res = (M_pred * self.dv_evals[i]) @ self.inv_dv_evecs[i] + self.Y_mean[i]
        res = res[0].detach().cpu().numpy()
        if self.dv_mask[i] is not None:
            full = np.zeros(len(self.dv_mask[i]))
            full[self.dv_mask[i]] = res
            return full
        return res

    def calculate(self, state, want_derived=True, **params):
        i = 0
        X = [params[p] for p in self.ord[i]]
        state["ggl"] = self.predict_data_vector(X,i)
        return True

    def get_can_support_params(self):
        return ['ggl']

    def get_ggl(self):
        return self.current_state['ggl']




