import torch, os, sys, yaml
import numpy as np
from datetime import datetime
from emulator import ResTRF, ResCNN, ResMLP, CNNMLP
import h5py as h5
import argparse
#-------------------------------------------------------------------------------
#-------------------------------------------------------------------------------
# Example how to run this program
#-------------------------------------------------------------------------------
#-------------------------------------------------------------------------------
#python external_modules/code/emulators/emultrf/emultraining/train_emulator.py \
#    --yaml projects/roman_real/emulators/dc1_nn_training.yaml \
#    --probe cosmic_shear \
#    --epochs 250 --batchsize 512 --learningrate 1e-3 --weight_decay 1e-4 \
#    --save_losses True --mask False --val_fraction 0.0 \
#    --data_path /path/to/emu_training_data/
# (run from $ROOTDIR; see projects/roman_real/scripts/dc1_emu_nntrain.sbatch)
#-------------------------------------------------------------------------------
#-------------------------------------------------------------------------------
# Command line args
#-------------------------------------------------------------------------------
#-------------------------------------------------------------------------------
def str2bool(v):
    # argparse type=bool treats any non-empty string (including "False") as True
    if isinstance(v, bool):
        return v
    if v.lower() in ('true', 't', 'yes', 'y', '1'):
        return True
    if v.lower() in ('false', 'f', 'no', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {v!r}")

parser = argparse.ArgumentParser(prog='train_emulator')
parser.add_argument("--yaml",
                    dest="yaml",
                    help="The training YAML containing the training_args block",
                    type=str,
                    required=True)
parser.add_argument("--root",
                    dest="root",
                    help="(unused; kept for backward compatibility)",
                    type=str,
                    default=None)
parser.add_argument("--fileroot",
                    dest="fileroot",
                    help="(unused; kept for backward compatibility)",
                    type=str,
                    default=None)
parser.add_argument("--data_path",
                    dest="data_path",
                    help="Directory holding the training/validation/test files. "
                         "Overrides train_args.training_data_path in the yaml.",
                    type=str,
                    default=None)
parser.add_argument("--epochs", 
                    dest="nepochs",
                    help="(int) number of training epochs",
                    type=int,
                    required=True)
parser.add_argument("--batchsize",
                    dest="bs",
                    help="batch size to use while training",
                    type=int,
                    required=True)
parser.add_argument("--learningrate", 
                    dest="lr",
                    help="learning rate to use while training. Default=1e-3",
                    type=float,
                    required=True)
parser.add_argument("--weight_decay",
                    dest="wd",
                    help="weight decay to use while training",
                    type=float,
                    default=0.0,
                    nargs='?')
parser.add_argument("--save_losses",
                    dest="sl",
                    help="save losses at each epoch (True/False)",
                    type=str2bool,
                    required=True)
parser.add_argument("--mask",
                    dest="mask",
                    help="mask the covariance (mask defined in dataset file) (True/False)",
                    type=str2bool,
                    required=True)
parser.add_argument("--probe",
                    dest="probe",
                    help="cosmic_shear | galaxy_galaxy_lensing | galaxy_clustering",
                    type=str,
                    choices=['cosmic_shear', 'galaxy_galaxy_lensing', 'galaxy_clustering'],
                    required=True)
parser.add_argument("--val_fraction",
                    dest="val_fraction",
                    help="Fraction of training data to use as validation split "
                         "(0.0 = use separate val files from yaml, default and recommended). "
                         "When > 0, a random (seed=42) val_fraction of the training data "
                         "is held out as validation. NOTE: MCMC-generated training data are "
                         "autocorrelated, so this split is not independent of training.",
                    type=float,
                    default=0.0)


args, unknown     = parser.parse_known_args()
if unknown:
    print('WARNING: ignoring unknown arguments:', unknown)
cobaya_yaml       = args.yaml
probe             = args.probe
nepochs           = args.nepochs
batch_size        = args.bs
learning_rate     = args.lr
weight_decay      = args.wd
save_losses       = args.sl
training_masked   = args.mask
val_fraction      = args.val_fraction
data_path         = args.data_path

#===================================================================================================
# covariance matrix read from file specified in the .dataset file specified in YAML
    
def get_cov(train_yaml, masked=False):
    with open(train_yaml,'r') as stream:
        config_args = yaml.safe_load(stream)

    lkl_args = config_args['likelihood'] # dataset file with dv_fid, mask, etc.
    _lkl = lkl_args[list(lkl_args.keys())[0]] # get for dataset file
    path = _lkl['path']
    data_file = _lkl['data_file']
    data = open(path+'/'+data_file, 'r')
 
    for line in data.readlines():
        split = line.split()
        # need: dv_fid, cov, mask.
        if(split[0] == 'cov_file'):
            cov_file = split[2]

    full_cov = np.loadtxt(path+'/'+cov_file)
    cov_scenario = full_cov.shape[1]
    size = int(np.max(full_cov[:])+1)

    cov = np.zeros((size,size))

    for line in full_cov:
        i = int(line[0])
        j = int(line[1])

        if(cov_scenario == 3):
            cov_ij = line[2]
        elif(cov_scenario == 4):
            cov_ij = line[2]+line[3]
        elif(cov_scenario == 10):
            cov_ij = line[8]+line[9]

        cov[i,j] = cov_ij
        cov[j,i] = cov_ij

    cov_inv = np.linalg.inv(cov)

    if ( masked==False ):
        return cov

    else:
        mask = get_mask(train_yaml).astype(bool)
        cov_masked = cov[mask][:,mask]
        cov_inv_masked = np.zeros((size,size))
        

        for i in range(size):
            for j in range(i,size):
                if(i!=j):
                    mask_row    = mask[i]
                    mask_column = mask[j]

                    cov_inv_masked[i,j] = cov[i,j] * mask_row * mask_column
                    cov_inv_masked[j,i] = cov_inv_masked[i,j]
                else:
                    cov_inv_masked[i,j] = cov[i,j]

        cov_inv_masked = np.linalg.inv(cov_inv_masked)[mask][:,mask]

        return np.linalg.inv(cov_inv_masked)

def get_mask(train_yaml):
    with open(train_yaml,'r') as stream:
        config_args = yaml.safe_load(stream)

    lkl_args = config_args['likelihood'] # dataset file with dv_fid, mask, etc.
    _lkl = lkl_args[list(lkl_args.keys())[0]] # get for dataset file
    path = _lkl['path']
    data_file = _lkl['data_file']
    data = open(path+'/'+data_file, 'r')
 
    for line in data.readlines():
        split = line.split()
        # need: dv_fid, cov, mask.
        if(split[0] == 'mask_file'):
            mask_file = split[2]

    mask = np.loadtxt(path+'/'+mask_file)
    idxs = np.argsort(mask[:,0])

    return mask[:,1][idxs]

def get_datavector(train_yaml):
    with open(train_yaml,'r') as stream:
        config_args = yaml.safe_load(stream)

    lkl_args = config_args['likelihood'] # dataset file with dv_fid, mask, etc.
    _lkl = lkl_args[list(lkl_args.keys())[0]] # get for dataset file
    path = _lkl['path']
    data_file = _lkl['data_file']
    data = open(path+'/'+data_file, 'r')
 
    for line in data.readlines():
        split = line.split()
        # need: dv_fid, cov, mask.
        if(split[0] == 'data_file'):
            dv_file = split[2]

    datavector = np.loadtxt(path+'/'+dv_file)
    idxs = np.argsort(datavector[:,0])

    return datavector[:,1][idxs]

#===================================================================================================
# a progress bar to display while training. I find tqdm to be a little strange looking.

def progress_bar(train_loss, valid_loss, start_time, epoch, total_epochs, optim):
    ''' 
    simple progress bar for training the emulator
    '''

    elapsed_time = int((datetime.now() - start_time).total_seconds())
    lr = optim.param_groups[0]['lr']
    epoch=epoch+1

    width = 20
    factor = int( width * (epoch/total_epochs) )
    bar = '['
    for i in range(width):
        if i < factor:
            bar += '#'
        else:
            bar += ' '
    bar += ']'

    remaining_time = int((elapsed_time / (epoch)) * (total_epochs - (epoch)))

    print('\r' + bar + ' ' +                                \
          f'Epoch {epoch:3d}/{total_epochs:3d} | ' +        \
          f'loss={train_loss:1.3e}({valid_loss:1.3e}) | ' + \
          f'lr={lr:1.2e} | ' +                              \
          f'time elapsed={elapsed_time:7d} s; time remaining={remaining_time:7d} s',end='')
    sys.stdout.flush()

#===================================================================================================
# training routine

def train_emulator(train_yaml, probe,
            nepochs=250, batch_size=32, learning_rate=1e-3, weight_decay=0,
            save_losses=False, val_fraction=0.0, data_path=None):
    '''
    routine to train an emulator. 

    string  train_yaml: the training YAML file. See 'projects/lsst_y1/EXAMPLE_TRAIN.yaml'
    boolean save_losses: save the training and validation loss to a text file 'losses_*.txt'
    '''
    print('')
    print('Probe =', probe)

    # TODO: get indices from cosmolike
    if probe=='galaxy_galaxy_lensing':
        start = 1080
        stop = 1995

    elif probe=='cosmic_shear':
        start = 0
        stop = 1080
        

    elif probe=='galaxy_clustering':
        start=1995
        stop = 2115

    else:
        raise NotImplementedError
    dv_idxs = np.array(range(start, stop))
    # if we want to train with a mask, get the mask, then we need to fix the sizes
    mask = np.ones(stop-start)
    
    # open the config file and get the arguments we want.
    with open(train_yaml,'r') as stream:
        args = yaml.safe_load(stream)

    # get training and validation_data
    if data_path is not None:
        PATH = data_path
    elif args['train_args']['training_data_path'][0] == '/':
        PATH = args['train_args']['training_data_path']
    else:
        PATH = os.environ.get("ROOTDIR") + '/' + args['train_args']['training_data_path']
    PATH = os.path.join(PATH, '')  # ensure trailing slash

    # get saving filenames
    model_filename = args['train_args'][probe]['extra_args']['file'][0]
    extra_filename = args['train_args'][probe]['extra_args']['extra'][0]
    losses_filename = os.path.splitext(model_filename)[0] + '_losses.txt'

    print('Model will be saved to:',model_filename,'and',extra_filename)
    print('')

    train_datavectors_file = PATH + args['train_args']['train_datavectors_file']
    train_parameters_file  = PATH + args['train_args']['train_parameters_file']

    valid_datavectors_file = PATH + args['train_args']['valid_datavectors_file']
    valid_parameters_file  = PATH + args['train_args']['valid_parameters_file']

    test_datavectors_file = PATH + args['train_args']['test_datavectors_file']
    test_parameters_file  = PATH + args['train_args']['test_parameters_file']

    print('Loading training data from:')
    print(train_datavectors_file)
    print(train_parameters_file)
    print('Loading validation data from:')
    print(valid_datavectors_file)
    print(valid_parameters_file)
    print('Loading testing data from:')
    print(test_datavectors_file)
    print(test_parameters_file)
    print('')

    # get the parameters
    sampled_params = args['train_args'][probe]['extra_args']['ord'][0]
    sampling_dim = len(sampled_params)

    print('Parameters are:')
    print(sampled_params)
    print('')

    # get device
    device = args['train_args'][probe]['extra_args']['device']

    # get model
    model_info = args['train_args'][probe]['extra_args']['extrapar'][0]

    if( 'TRF' == model_info['MLA'] ):
        model = ResTRF(sampling_dim, 
            int(np.sum(mask)),#model_info['OUTPUT_DIM'], 
            model_info['INT_DIM_RES'], 
            model_info['INT_DIM_TRF'],
            model_info['NC_TRF'])
    elif( 'MLP' == model_info['MLA'] ):
        model = ResMLP(sampling_dim,
            int(np.sum(mask)),#model_info['OUTPUT_DIM'],
            model_info['INT_DIM_RES'])
    elif( 'CNN' == model_info['MLA'] ):
        model = ResCNN(sampling_dim,
            int(np.sum(mask)),
            model_info['INT_DIM_RES'],
            model_info['CNN_DIM'],
            model_info['KERNEL_DIM'])
    elif( 'CNNMLP' == model_info['MLA'] ):
        model = CNNMLP(sampling_dim,
            int(np.sum(mask)),
            model_info['INT_DIM_RES'],
            model_info['CNN_DIM'],
            kernel_size=model_info.get('KERNEL_DIM', 5),
            cnn_out_ch=model_info.get('CNN_OUT_CH', 16),
            stride=model_info.get('CNN_STRIDE', 16),
            padding=model_info.get('CNN_PADDING', 2),
            dropout=model_info.get('DROPOUT', 0.0))
    else:
        raise NotImplementedError
    print('Model output shape (# unmasked elements) =',int(np.sum(mask)))
    print('')

    # load and preprocess the data
    print('Processing the data. May take some time...')

    # read the header from the train_parameters:
    # The file may start with other comment lines ("# nwalkers=N",
    # "# Uniform Sampling", ...) before the column-name header
    # "# weights lnp param1 param2 ...". Use the first comment line that
    # contains every sampled parameter.
    def read_param_header(filepath):
        with open(filepath) as f:
            for line in f:
                if not line.startswith('#'):
                    break
                cols = line[1:].split()
                if all(p in cols for p in sampled_params):
                    return np.array(cols)
        raise ValueError(f"Could not find a header with all of {sampled_params} in {filepath}")

    train_params = read_param_header(train_parameters_file)
    valid_params = read_param_header(valid_parameters_file)
    test_params  = read_param_header(test_parameters_file)

    train_idxs = []
    valid_idxs = []
    test_idxs  = []
    
    for p in sampled_params:
        train_idxs.append(np.where(train_params==p)[0][0])
        valid_idxs.append(np.where(valid_params==p)[0][0])
        test_idxs.append(np.where(test_params==p)[0][0])

    # load the data of the given train_prefix and valid_prefix. Leave on cpu to save vram!
    # overwrite with my own manually so I can combine files. Add this functionality later!
    #print(f_train)
    #x_train = torch.as_tensor(f_train)

    x_train = torch.as_tensor(np.loadtxt(train_parameters_file)[:,train_idxs],dtype=torch.float32)
    y_train = torch.as_tensor(np.load(train_datavectors_file)[:,dv_idxs],dtype=torch.float32)

    if val_fraction > 0.0:
        n_total = x_train.shape[0]
        n_val   = max(1, int(n_total * val_fraction))
        n_train = n_total - n_val
        # Shuffle with a fixed seed so train and val draw from the same
        # distribution (MCMC chains are chronological, so without shuffling
        # the last chunk is more converged/concentrated than the first).
        rng = torch.Generator()
        rng.manual_seed(42)
        perm = torch.randperm(n_total, generator=rng)
        train_idx = perm[:n_train]
        val_idx   = perm[n_train:]
        print(f'Using {n_val}/{n_total} shuffled training samples as validation split '
              f'(val_fraction={val_fraction}, seed=42)')
        x_valid = x_train[val_idx]
        y_valid = y_train[val_idx]
        x_train = x_train[train_idx]
        y_train = y_train[train_idx]
        # still load the test set from file
        x_test = torch.as_tensor(np.loadtxt(test_parameters_file)[:,test_idxs],dtype=torch.float32)
        y_test = torch.as_tensor(np.load(test_datavectors_file)[:,dv_idxs],dtype=torch.float32)
    else:
        x_valid = torch.as_tensor(np.loadtxt(valid_parameters_file)[:,valid_idxs],dtype=torch.float32)
        y_valid = torch.as_tensor(np.load(valid_datavectors_file)[:,dv_idxs],dtype=torch.float32)
        x_test = torch.as_tensor(np.loadtxt(test_parameters_file)[:,test_idxs],dtype=torch.float32)
        y_test = torch.as_tensor(np.load(test_datavectors_file)[:,dv_idxs],dtype=torch.float32)

    # the data generator stores failed cosmologies as all-zero data vectors;
    # drop them so they do not enter training/validation/testing as outliers
    def drop_failed(x, y, name):
        good = torch.any(y != 0, dim=1)
        nbad = int((~good).sum())
        if nbad > 0:
            print(f'Dropping {nbad}/{len(good)} failed (all-zero) {name} data vectors')
        return x[good], y[good]
    x_train, y_train = drop_failed(x_train, y_train, 'training')
    x_valid, y_valid = drop_failed(x_valid, y_valid, 'validation')
    x_test,  y_test  = drop_failed(x_test,  y_test,  'test')

    # convert data. The covariance spans many orders of magnitude, so do the
    # eigendecomposition in float64 and cast the results to float32 afterwards.
    covmat64 = torch.as_tensor(get_cov(train_yaml,masked=training_masked)[start:stop, start:stop],dtype=torch.float64)
    #dv_fid = torch.as_tensor(torch.mean(y_train[dv_idxs],axis=0),dtype=torch.float64)
    dv_fid = torch.as_tensor(get_datavector(train_yaml)[dv_idxs],dtype=torch.float32)

    # normalize the input parameters
    samples_mean = torch.Tensor(x_train.mean(axis=0, keepdims=True))
    samples_std  = torch.Tensor(x_train.std(axis=0, keepdims=True))

    x_train = torch.div( (x_train - samples_mean), 5.0*samples_std)
    x_valid = torch.div( (x_valid - samples_mean), 5.0*samples_std)
    x_test  = torch.div( (x_test  - samples_mean), 5.0*samples_std)

    # samples_cov  = torch.Tensor(torch.cov(torch.t(x_train)))
    # s_evals, s_evecs = torch.linalg.eigh(samples_cov)
    # x_train = torch.div((x_train - samples_mean) @ s_evecs, 8.0 * torch.sqrt(s_evals))
    # x_valid = torch.div((x_valid - samples_mean) @ s_evecs, 8.0 * torch.sqrt(s_evals))
    # x_test  = torch.div((x_test  - samples_mean) @ s_evecs, 8.0 * torch.sqrt(s_evals))

    # x_scale = torch.max(x_train) - torch.min(x_train)
    # x_train = x_train/x_scale
    # x_valid = x_valid/x_scale
    # x_test  = x_test /x_scale



    # diagonalize the training datavectors
    dv_evals64, dv_evecs64 = torch.linalg.eigh(covmat64)
    if torch.any(dv_evals64 <= 0):
        raise ValueError('Covariance matrix is not positive definite for probe ' + probe)
    dv_evals = dv_evals64.to(torch.float32)
    dv_evecs = dv_evecs64.to(torch.float32)
    #inv_covmat = torch.diag(1/dv_evals).type(torch.float32).to(device)

    y_train = torch.div( (y_train - dv_fid) @ dv_evecs, torch.sqrt(dv_evals))
    y_valid = torch.div( (y_valid - dv_fid) @ dv_evecs, torch.sqrt(dv_evals))
    y_test  = torch.div( (y_test  - dv_fid) @ dv_evecs, torch.sqrt(dv_evals))

    y_scale = 1.0#torch.max(y_train) - torch.min(y_train)
    #print(y_scale)

    # convert to float32
    x_train = torch.as_tensor(x_train,dtype=torch.float32)
    y_train = torch.as_tensor(y_train,dtype=torch.float32)
    x_valid = torch.as_tensor(x_valid,dtype=torch.float32)
    y_valid = torch.as_tensor(y_valid,dtype=torch.float32)
    x_test  = torch.as_tensor(x_test, dtype=torch.float32)
    y_test  = torch.as_tensor(y_test, dtype=torch.float32)

    # I'm going to try adding a new transform that just rescales everything to be between 0 and 1.
    #rescale = torch.max(y_train) - torch.min(y_train)
    #rescale = rescale.to(device)
    #print(rescale.get_device())
    output_dim = int(np.sum(mask))

    # setup ADAM optimizer and reduce_lr scheduler
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, 'min',patience=15,factor=0.5)
     
    # load the data into loaders
    model.to(device)

    trainset    = torch.utils.data.TensorDataset(x_train, y_train)
    validset    = torch.utils.data.TensorDataset(x_valid, y_valid)

    # shuffle the training set every epoch: the data come from MCMC chains and
    # are ordered/autocorrelated, so unshuffled batches are highly correlated
    loader_rng = torch.Generator()
    loader_rng.manual_seed(1234)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True,  drop_last=True,  num_workers=0, generator=loader_rng)
    validloader = torch.utils.data.DataLoader(validset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)

    # begin training
    print('\rBegin training...',end='')
    train_start_time = datetime.now()

    losses_train = []
    losses_valid = []
    loss = 100.
    best_valid = np.inf
    best_epoch = -1
    best_state = None

    for e in range(nepochs):
        model.train()

        # training loss
        losses = []
        for i, data in enumerate(trainloader):    
            X       = data[0].to(device)
            Y_batch = data[1].to(device)
            Y_pred  = model(X)*y_scale

            # PCA part
            diff = Y_batch - Y_pred
            chi2 = torch.bmm(diff.view(batch_size,1,output_dim), diff.view(batch_size, output_dim, 1))

            # loss = torch.mean(chi2)                      # ordinary chi2
            # loss = torch.mean((1+2*chi2)**(1/2))-1       # hyperbola
            loss = torch.mean(chi2**(1/2))                 # sqrt(chi2)

            losses.append(loss.cpu().detach().numpy())

            optim.zero_grad()
            loss.backward()
            optim.step()

        losses_train.append(np.mean(losses))

        ###validation loss
        losses=[]
        with torch.no_grad():
            model.eval()
            losses = []
            for i, data in enumerate(validloader):  
                X_v       = data[0].to(device)
                Y_v_batch = data[1].to(device)
                Y_v_pred = model(X_v)*y_scale

                diff_v = Y_v_batch - Y_v_pred
                #chi2_v = torch.diag(diff_v @ torch.t(diff_v))
                n_v = diff_v.shape[0]
                chi2_v = torch.bmm(diff_v.view(n_v,1,output_dim), diff_v.view(n_v, output_dim, 1))


                # loss_vali = torch.mean(chi2_v)                      # ordinary chi2
                # loss_vali = torch.mean((1+2*chi2_v)**(1/2))-1       # hyperbola
                loss_vali = torch.mean(chi2_v**(1/2))                 # sqrt(chi2)

                losses.append(float(loss_vali.cpu().detach().numpy()))

            losses_valid.append(np.mean(losses))

            scheduler.step(losses_valid[e])
            optim.zero_grad()

            # keep the weights with the lowest validation loss
            if losses_valid[-1] < best_valid:
                best_valid = losses_valid[-1]
                best_epoch = e
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


        progress_bar(losses_train[-1],losses_valid[-1],train_start_time, e, nepochs, optim)

    print('')
    print(f'Best validation loss {best_valid:1.3e} at epoch {best_epoch+1}; saving those weights')
    model.load_state_dict(best_state)

    if ( save_losses ):
        np.savetxt(losses_filename, np.array([losses_train,losses_valid],dtype=np.float32),
                   header='row 0: training loss per epoch; row 1: validation loss per epoch')
        print('Losses saved to:', losses_filename)

    # save the model
    torch.save(model.state_dict(), model_filename)
    with h5.File(extra_filename, 'w') as f:
        f['sample_mean']  = samples_mean
        #f['s_evecs']       = s_evecs
        #f['s_evals']       = s_evals
        f['sample_std']   = 5.0*samples_std
        f['dv_fid']        = dv_fid
        f['dv_evals']      = torch.sqrt(dv_evals)
        f['dv_evecs']      = dv_evecs
        #f['rescaling']     = rescale
        f['train_params']  = sampled_params
        #f['model_info']    = model_info


    # now lets test the model
    print('')
    print('Testing the model...')
    print('')
    # Reminder:
    # C = UDU^{-1}
    # dv_norm = D^{-1/2} U^{-1} dv
    # where D is diagonal and U is orthogonal, so
    # dv_norm.T = dv.T U D^{-1/2}
    # 
    # chi2 = dv.T @ C^{-1} @ dv
    #      = dv.T @ UD^{-1}U^{-1} @ dv
    #      = dv.T U @ D^{-1/2} D^{-1/2} @ U^{-1} dv
    #      = (dv.T U D^{-1/2}) @ (D^{-1/2} U^{-1} dv)
    #      = dv_norm.T @ dv_norm
    # and dv_norm is just the model output!
    def batched_delta_chi2(x, y, bs=4096):
        # evaluate in batches: pushing the full training set through the
        # network in one call exhausts GPU memory
        out = []
        for i in range(0, len(x), bs):
            Y_p  = model(x[i:i+bs].to(device))*y_scale
            diff = y[i:i+bs].to(device) - Y_p
            out.append((diff*diff).sum(dim=1).cpu())
        return torch.cat(out)

    with torch.no_grad():
        model.eval()

        delta_chi2 = batched_delta_chi2(x_test, y_test)

        print('Testing results.')
        print('Mean   Delta Chi2 = {:1.3e}'.format(float(torch.mean(delta_chi2))))
        print('Median Delta Chi2 = {:1.3e}'.format(float(torch.median(delta_chi2))))
        for q in (0.68, 0.95, 0.99):
            print('{:d}% quantile Delta Chi2 = {:1.3e}'.format(int(q*100), float(torch.quantile(delta_chi2, q))))
        print('N points with Chi2 > 1  :', int((delta_chi2 >= 1).sum()), '/', len(delta_chi2))
        print('N points with Chi2 > 0.2:', int((delta_chi2 > 0.2).sum()), '/', len(delta_chi2))

        # mean Delta chi2 on the validation and training sets (overfitting check)
        print('Mean Delta Chi2 (validation) = {:1.3e}'.format(float(torch.mean(batched_delta_chi2(x_valid, y_valid)))))
        print('Mean Delta Chi2 (training)   = {:1.3e}'.format(float(torch.mean(batched_delta_chi2(x_train, y_train)))))

        # Done :)
        print('\nDone!')

    return

if __name__ == "__main__":
    train_emulator(cobaya_yaml, probe,
        nepochs, batch_size, learning_rate, weight_decay,
        save_losses, val_fraction, data_path)
