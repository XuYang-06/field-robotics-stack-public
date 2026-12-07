"""A measured loaded outline, never inferred from the workpiece picture."""
import math
from .config import finite,vector


def planning_radius(profile,envelope):
    outline=envelope.get('loaded_outline_xy_m')
    margin=envelope.get('clearance_margin_m')
    if (not isinstance(outline,list) or len(outline)<3 or not all(vector(p,2) for p in outline)
            or not finite(margin) or margin<0):
        raise ValueError('带件外廓及避障余量尚未标定')
    base=math.hypot(profile['base_length']/2,profile['base_width']/2)
    load=max(math.hypot(*point) for point in outline)
    return max(base,load)+margin


def derive_profile(path,envelope,output):
    import yaml
    from pathlib import Path
    config=yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    profile=config['wheeled_base']
    radius=planning_radius(profile,envelope)
    profile['planning_radius_override']=radius
    # A derived file lives in runtime/, so resolve the original relative mask.
    mask=profile.get('self_filter_surface_path')
    if mask:
        candidate=Path(mask)
        if not candidate.is_absolute():
            profile['self_filter_surface_path']=str((Path(path).parent/candidate).resolve())
    target=Path(output)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding='utf-8')
    return str(target.resolve()),radius
