from .envprobe_simple import EnvProbeSimpleMethod


class EnvProbeSimpleCD(EnvProbeSimpleMethod):
    name = "envprobe_simple_cd"
    method_hint = ("Maintain accurate criticality / required_for fields. "
                   "Probing triggered when (criticality + dependency_role) score is high.")
    _use_c = True
    _use_s = False
    _use_u = False
    _use_d = True
