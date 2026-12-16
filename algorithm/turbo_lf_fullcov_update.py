"""Incremental conditioning on correlated, discrepancy-corrected pseudo-data."""
import numpy as np


def append_error_covariance(temp,error,n_hf,x,pseudo,main_noise_raw,pending):
    """Add R_delta(P,x) to the noise cross-column in original response units.

    Main GP covariance C = K_H + observation_noise. Completed HF observations
    retain their learned diagonal noise; the pseudo-observation block receives
    Sigma_delta(P,P) plus the same diagonal noise. Cross-noise between completed
    HF and pseudo-data is zero in this approximation. Error GP is batch-frozen.
    No residual-based variance multiplier is used.
    """
    x=np.asarray(x,dtype=float)
    if len(temp.X)!=n_hf+len(pending):
        raise ValueError('Pending points do not match temporary GP rows')
    P=np.vstack([*pending,x]) if len(pending) else x[None,:]
    column=error.posterior_covariance(P,x[None,:])[:,0]
    if not np.all(np.isfinite(column)):
        raise ValueError('Nonfinite discrepancy covariance')
    latent_variance=max(float(column[-1]),0.)
    cross=np.r_[np.zeros(n_hf),column[:-1]]
    assigned_noise=float(main_noise_raw)+latent_variance
    temp.append(x,pseudo,assigned_noise,noise_cross_raw=cross)
    return {'assigned_noise_raw':assigned_noise,'latent_discrepancy_variance':latent_variance,
            'discrepancy_cross_covariance_raw':column[:-1].tolist(),
            'uncertainty_weighting':'full_latent_error_covariance'}


def pending_noise_matrix(error,pending,main_noise_raw):
    P=np.asarray(pending)
    S=error.posterior_covariance(P,P)
    S=(S+S.T)/2
    diagonal=np.diag_indices_from(S)
    S[diagonal]=np.maximum(S[diagonal],0.)
    return S+np.eye(len(P))*main_noise_raw
