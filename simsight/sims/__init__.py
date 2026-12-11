def load_sim(sim,data_path,snap_files=None,halo_files=None):
    """
    Used to load a simulation given a data path. 
    """
    
    sim = sim.lower()

    if 'tng' in sim:
        from .tng import TNG_SightlineSim as SimClass
    
    elif 'simba' in sim:
        from .simba import SIMBA_SightlineSim as SimClass

    else:
        raise ValueError(f"Unknown simulation '{sim}'. Currenlty supported: 'TNG', 'SIMBA'.")

    return SimClass(data_path,snap_files=snap_files,halo_files=halo_files)
