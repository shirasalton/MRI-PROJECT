import argparse
import h5py
import os
import pathlib

import numpy as np
import sigpy as sp
import torch
import cupy as cp

from sigpy.mri import app

DIR = os.path.dirname(os.path.realpath(__file__))

# %%
def get_traj(N_spokes=13, N_time=1, base_res=320, gind=1):

    N_tot_spokes = N_spokes * N_time

    N_samples = base_res * 2

    base_lin = np.arange(N_samples).reshape(1, -1) - base_res

    tau = 0.5 * (1 + 5**0.5) #golden angle
    base_rad = np.pi / (gind + tau - 1) 

    base_rot = np.arange(N_tot_spokes).reshape(-1, 1) * base_rad #sets the amplitude 

    traj = np.zeros((N_tot_spokes, N_samples, 2))
    traj[..., 0] = np.cos(base_rot) @ base_lin #real part
    traj[..., 1] = np.sin(base_rot) @ base_lin #imagenary part

    traj = traj / 2 #shift the res into output res

    traj = traj.reshape(N_time, N_spokes, N_samples, 2) #make it intoo 4d

    return np.squeeze(traj)#remove time if we did a static scan

# %% compute coil sensitivity maps
def get_coil(ksp, device=sp.Device(-1)):

    N_coils, N_spokes, N_samples = ksp.shape

    base_res = N_samples // 2

    ishape = [N_coils] + [base_res] * 2

    traj = get_traj(N_spokes=N_spokes, N_time=1,
                    base_res=base_res, gind=1)

    dcf = (traj[..., 0]**2 + traj[..., 1]**2)**0.5 #TO COMPENSATE FOR THE OVEREXPRESSION OF LOWER FREQUNCIES

    F = sp.linop.NUFFT(ishape, traj) #interpolaztion to take the cartesein values of each pixel and find the place in the matrix

    cim = F.H(ksp * dcf) #transform it to a picture
    cim = sp.fft(cim, axes=(-2, -1)) #regular fft to go to cartesein freq

    mps = app.EspiritCalib(cim, device=device).run()  #calculte the affect of each coil on each pixel
    return sp.to_device(mps)


# %%
if __name__ == "__main__":

    # %% parse
    parser = argparse.ArgumentParser(description='run dce reconstruction.')

    parser.add_argument('--dir', type=str,
                        default='fastMRI_breast_001_1',
                        help='the directory where raw .h5 data is stored')

    parser.add_argument('--data',
                        default='fastMRI_breast_001_1.h5',
                        help='radial k-space data')

    parser.add_argument('--spokes_per_frame', type=int, default=12,
                        help='number of spokes per frame')

    parser.add_argument('--slice_idx', type=int, default=0,
                        help='which slice index for the reconstruction to begin with')

    parser.add_argument('--slice_inc', type=int, default=1,
                        help='number of slices to be reconstructed')

    parser.add_argument('--center_partition', type=int, default=31,
                        help='the center partition index [default: 31]')

    parser.add_argument('--images_per_slab', type=int, default=192,
                        help='total number of images per slab [default: 192]')

    args = parser.parse_args()

    device = sp.Device(0 if torch.cuda.is_available() else -1)
    print('> device ', device)

    OUT_DIR = args.dir


    # %% read in k-space data
    IN_DIR = args.dir + '/' + args.data #chain dir
    #print('> read in data ', IN_DIR) 
    f = h5py.File(IN_DIR, 'r') #save readonly
    ksp_f = f['kspace'][:].T #take the kspace sampling from h5
    ksp_f = np.transpose(ksp_f, (4, 3, 2, 1, 0)) #why?
    print('> kspace shape ', ksp_f.shape)
    f.close()

    ksp = np.empty(ksp_f.shape[1:], dtype=np.complex64) #make it a 1D array of complex numbers
    ksp.real = ksp_f[0]
    ksp.imag = ksp_f[1]
    del ksp_f
    ksp = np.transpose(ksp, (3, 2, 0, 1)) #np fft needs it last

    # zero-fill the slice dimension
    partitions = ksp.shape[0] #how many z slices are there?
    shift = int(args.images_per_slab / 2 - args.center_partition) #the requiered offset for the center of kspace to be in the center of our matrix

    ksp_zf = np.zeros_like(ksp, shape=[args.images_per_slab] + list(ksp.shape[1:])) #change the dimenstions for the required ones and pad with zeros along z axis
    ksp_zf[shift : shift + partitions, ...] = ksp #copy the rest and place in the right offset
    del ksp

    for c in range(ksp_zf.shape[1]): #fft along the z axis
        ksp_zf[:, c] = sp.fft(ksp_zf[:, c], axes=(0,))

    # keep only requested slices after z-fft to save RAM
    if args.slice_idx >= 0:
        ksp_zf = ksp_zf[args.slice_idx : args.slice_idx + args.slice_inc]

    N_slices, N_coils, N_spokes, N_samples = ksp_zf.shape

    base_res = N_samples // 2 

    N_time = N_spokes // args.spokes_per_frame #how many frames we have

    N_spokes_prep = N_time * args.spokes_per_frame #the remainder spokes

    ksp_redu = ksp_zf[:, :, :N_spokes_prep, :] #gets rid of the remaninig spokes
    print('  ksp_redu shape: ', ksp_redu.shape)

    # %% retrospecitvely split spokes
    ksp_prep = np.swapaxes(ksp_redu, 0, 2)
    del ksp_redu # free unused array from RAM
    ksp_prep_shape = ksp_prep.shape
    ksp_prep = np.reshape(ksp_prep, [N_time, args.spokes_per_frame] + list(ksp_prep_shape[1:])) # splits the spokes into time frames
    ksp_prep = np.transpose(ksp_prep, (3, 0, 2, 1, 4))
    ksp_prep = ksp_prep[:, :, None, :, None, :, :]
    print('  ksp_prep shape: ', ksp_prep.shape)

    # %% trajectories
    traj = get_traj(N_spokes=args.spokes_per_frame,
                    N_time=N_time, base_res=base_res,
                    gind=1)
    print('  traj shape: ', traj.shape)

    # %% slice-by-slice recon
    slice_loop = range(N_slices)
    start_idx = max(0, args.slice_idx)

    acq_slices = []

    for s in slice_loop:
        print('>>> slice ', str(start_idx + s).zfill(3))

        # coil sensitivity maps
        print('> compute coil sensitivity maps')
        C = get_coil(ksp_zf[s], device=device)
        C = C.reshape(1, 1, 1, C.shape[-3], 1, C.shape[-2], C.shape[-1])
        print('  coil shape: ', C.shape)

        # recon
        k1 = ksp_prep[s]
        R1 = app.HighDimensionalRecon(k1, C,
                        combine_echo=False,
                        lamda=0.001,
                        coord=traj,
                        regu='TV', regu_axes=[0],
                        max_iter=10,
                        solver='ADMM', rho=0.1,
                        device=device,
                        show_pbar=False,
                        verbose=True).run()

        acq_slices.append(sp.to_device(R1))
        del C, k1, R1
        cp.get_default_memory_pool().free_all_blocks()

    acq_slices = np.squeeze(np.abs(np.array(acq_slices)))

    # save recon files
    f = h5py.File(OUT_DIR + '/' + args.dir + '_processed.h5', 'w')
    dset = f.create_dataset('temptv', data=acq_slices)
    dset.attrs['spokes_per_frame'] = args.spokes_per_frame
    dset.attrs['number_of_frames'] = N_time
    dset.attrs['number_of_slices'] = N_slices
    f.close()
