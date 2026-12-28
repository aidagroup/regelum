"""Minimal PyFMI-compatible wrapper over FMPy for the OMG FMU (FMI 2.0 Model Exchange).

OMG (openmodelica-microgrid-gym) imports ``from pyfmi import load_fmu`` and uses a
small subset of the PyFMI API.  PyFMI from PyPI is pinned to Python <=3.6 wheels
and newer PyFMI needs a compiled FMI Library; FMPy is a pure-Python FMI
implementation available in the OMG venv, so this module reproduces only the
methods OMG calls on top of FMPy's ``fmu2.FMU2Model``.
"""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import OrderedDict

import fmpy
from fmpy.fmi2 import FMU2Model, fmi2Real


class _FakeScalarVariable:
    def __init__(self, name, value_reference):
        self.name = name
        self.value_reference = value_reference


class _EventInfo:
    def __init__(self, needed=False, terminate=False):
        self.newDiscreteStatesNeeded = bool(needed)
        self.terminateSimulation = bool(terminate)
        self.nominalsOfContinuousStatesChanged = False
        self.valuesOfContinuousStatesChanged = False
        self.nextEventTimeDefined = False
        self.nextEventTime = float("inf")


class FMUModelME2:
    def __init__(self, path, log_file_name=None):
        self.path = path
        self.log_file_name = log_file_name
        self.md = fmpy.read_model_description(path)
        self.unzipdir = tempfile.mkdtemp(prefix="omg_fmu_")
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(self.unzipdir)
        self.model = FMU2Model(
            guid=self.md.guid,
            modelIdentifier=self.md.modelExchange.modelIdentifier,
            unzipDirectory=self.unzipdir,
            instanceName="grid_network",
        )
        self.model.instantiate(visible=False, loggingOn=False)

        self._names = {}
        self._vrs = {}
        for var in self.md.modelVariables:
            self._names[var.name] = int(var.valueReference)
            self._vrs[int(var.valueReference)] = var.name

        self._states = self._parse_state_layout(path)
        self._n_states = len(self._states["state_vrs"])
        self._derivs = self._parse_derivative_layout(path)
        self._time = 0.0
        self._event_info = _EventInfo()

    @staticmethod
    def _parse_model_vars(path):
        with zipfile.ZipFile(path, "r") as zf:
            root = ET.fromstring(zf.read("modelDescription.xml"))
        variables = list(root.find("ModelVariables"))
        return variables

    def _parse_state_layout(self, path):
        variables = self._parse_model_vars(path)
        names = []
        vrs = []
        derivative_names = {}
        for var in variables:
            real = var.find("Real")
            if real is None:
                continue
            der = real.get("derivative")
            if der is None:
                continue
            state_var = variables[int(der) - 1]
            names.append(state_var.get("name"))
            vrs.append(int(state_var.get("valueReference")))
            derivative_names[state_var.get("name")] = var.get("name")
        return {
            "state_names": names,
            "state_vrs": vrs,
            "derivative_names": derivative_names,
        }

    def _parse_derivative_layout(self, path):
        variables = self._parse_model_vars(path)
        names = []
        vrs = []
        state_names = []
        for var in variables:
            real = var.find("Real")
            if real is None:
                continue
            der = real.get("derivative")
            if der is None:
                continue
            state_var = variables[int(der) - 1]
            names.append(var.get("name"))
            vrs.append(int(var.get("valueReference")))
            state_names.append(state_var.get("name"))
        return {
            "derivative_names": names,
            "derivative_vrs": vrs,
            "state_names": state_names,
        }

    # --- PyFMI API used by OMG ---
    def reset(self):
        return self.model.reset()

    def setup_experiment(self, start_time=0.0, **kwargs):
        self._time = float(start_time)
        return self.model.setupExperiment(startTime=self._time)

    def initialize(self):
        self.model.enterInitializationMode()
        self.model.exitInitializationMode()

    def get_variable_valueref(self, name):
        return self._names[name]

    def get_real(self, idx):
        import numpy as np

        return np.asarray(
            self.model.getReal([int(i) for i in idx]), dtype=float
        )

    def set(self, *args):
        if len(args) == 2 and isinstance(args[0], (tuple, list)):
            names, values = args
            vrs = [self._names[str(n)] for n in names]
            vals = [float(v) for v in values]
        else:
            pairs = args
            vrs = []
            vals = []
            for name, value in pairs:
                vrs.append(self._names[str(name)])
                vals.append(float(value))
        self.model.setReal(vrs, vals)

    def get_states_list(self):
        return OrderedDict(
            (
                name,
                _FakeScalarVariable(name, vr),
            )
            for name, vr in zip(
                self._states["state_names"], self._states["state_vrs"]
            )
        )

    def get_derivatives_list(self):
        return OrderedDict(
            (
                name,
                _FakeScalarVariable(name, vr),
            )
            for name, vr in zip(
                self._derivs["derivative_names"], self._derivs["derivative_vrs"]
            )
        )

    def get_directional_derivative(self, var_ref, func_ref, v):
        import numpy as np

        # PyFMI: var_ref = states (known), func_ref = derivatives (unknown).
        result = self.model.getDirectionalDerivative(
            list(func_ref), list(var_ref), list(np.asarray(v, dtype=float))
        )
        return np.asarray(result, dtype=float)

    @property
    def continuous_states(self):
        import numpy as np

        buf = (fmi2Real * self._n_states)()
        self.model.getContinuousStates(buf, self._n_states)
        return np.asarray(list(buf), dtype=float)

    @continuous_states.setter
    def continuous_states(self, values):
        import numpy as np

        arr = np.ascontiguousarray(np.asarray(values, dtype=float))
        buf = (fmi2Real * self._n_states)(*arr)
        self.model.setContinuousStates(buf, self._n_states)

    def get_derivatives(self):
        import numpy as np

        buf = (fmi2Real * self._n_states)()
        self.model.getDerivatives(buf, self._n_states)
        return np.asarray(list(buf), dtype=float)

    @property
    def time(self):
        return self._time

    @time.setter
    def time(self, val):
        self._time = float(val)
        self.model.setTime(self._time)

    def get_event_info(self):
        return self._event_info

    def enter_event_mode(self):
        self.model.enterEventMode()

    def event_update(self):
        info = self.model.newDiscreteStates()
        self._event_info = _EventInfo(info[0], info[1])
        return self._event_info

    def enter_continuous_time_mode(self):
        self.model.enterContinuousTimeMode()

    def freeInstance(self):
        try:
            self.model.freeInstance()
        except Exception:
            pass


def load_fmu(path, log_file_name=None):
    return FMUModelME2(path, log_file_name=log_file_name)
