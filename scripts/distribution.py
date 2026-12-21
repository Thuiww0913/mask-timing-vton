"""Compute Table 3 distribution metrics given complete, ordered CleanFID embeddings."""
import argparse
import numpy as np


def distribution(real, generated):
    for x in (real,generated):
        if x.shape != (2032,2048) or not np.isfinite(x).all():
            raise ValueError("Expected a complete finite 2032 x 2048 feature matrix")
    from cleanfid import fid
    def moments(x):
        return np.mean(x,axis=0),np.cov(x,rowvar=False)
    f = fid.frechet_distance(*moments(real),*moments(generated))
    state = np.random.get_state()
    try:
        np.random.seed(12032026)
        k = fid.kernel_distance(real,generated,num_subsets=100,max_subset_size=1000)
    finally:
        np.random.set_state(state)
    return float(f),float(k)*1000


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("real")
    parser.add_argument("generated")
    args=parser.parse_args()
    f,k=distribution(*(np.load(path,allow_pickle=False) for path in (args.real,args.generated)))
    print(f"FID {f:.6f}  KID x 1000 {k:.6f}")
