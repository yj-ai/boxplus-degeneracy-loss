"""Load the classes and functions of train_toric_L8.py without executing its top-level training script.
Only Import / ClassDef / FunctionDef nodes are executed, so NBP_oc, readAlist, alistToNumpy, optimization_step,
addDeploarizationErrorGiveEp and addErrorGivenWeight are the original code."""
import ast, os, types

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "train_toric_L8.py")

def load(path=_SRC):
    src = open(path).read()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef))]
    mod = types.ModuleType("nbp_orig_code")
    mod.__dict__["__file__"] = path
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), mod.__dict__)
    return mod

_mod = load()
NBP_oc = _mod.NBP_oc
readAlist = _mod.readAlist
alistToNumpy = _mod.alistToNumpy
addDeploarizationErrorGiveEp = _mod.addDeploarizationErrorGiveEp
addErrorGivenWeight = _mod.addErrorGivenWeight
original_optimization_step = _mod.optimization_step
