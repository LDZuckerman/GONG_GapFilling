import torch
from torch.utils.data import Dataset, TensorDataset, DataLoader
import torch.optim as optim
import numpy as np
import sys
import argparse
import json, pickle
import os, shutil
from datetime import datetime
sys.path.append('GONG_GapFilling/GONG_GapFilling/Utils')
from utils import run_utils, data_utils, models


def run_model(d, gpu, continue_train, test_only=False, debug=False):
    
    ###############
    # test_only = True
    ###############
    
    # Set out and data dirs
    name = d['name'] 
    outdir = "../model_runs" 
    exp_outdir = f'{outdir}/{name}/'
    
    # If continueing a previous training run, rename old files
    continue_train = False if continue_train in ['False', False] else int(continue_train)
    if continue_train: # Integars evaluate True
        print(f'Continueing training of {name} - relabeling previous outputs with previous number of epochs')
        # prev_epochs = np.sort([int(f.replace('epoch','').replace('_examples.png','')) for f in os.listdir(exp_outdir) if 'examples.png' in f])[-1] # prev_dict['num_epochs']
        prev_epochs = np.min([int(f.replace('_examples.png','').replace('epoch','')) for f in os.listdir(exp_outdir) if '.png' in f])  # if we are continuing a crashed run, then the prev epochs is NOT the number in the exp dict, but instead the number that actually got saved
        print(f'   Found {prev_epochs} previous epochs')
        add_epochs = continue_train 
        preds_files = [f for f in os.listdir(exp_outdir) if 'test_preds' in f] # for some models, have already created test preds on different datasets
        for f in preds_files:
            os.rename(f'{exp_outdir}/{f}', f'{exp_outdir}/{f}_e{prev_epochs}')
        metrics_files = [f for f in os.listdir(exp_outdir) if 'metrics' in f] # for some models, have already created test preds on different datasets
        for f in metrics_files: 
            os.rename(f'{exp_outdir}/{f}', f'{exp_outdir}/{f.replace(".pkl",f"_e{prev_epochs}.pkl")}')
        loss_files = [f for f in os.listdir(exp_outdir) if 'loss' in f] # losses or train_losses and val_losses
        for f in loss_files: 
            os.rename(f'{exp_outdir}/{f}', f'{exp_outdir}/{f.replace(".pkl",f"_e{prev_epochs}.pkl")}')
        os.rename(f'{exp_outdir}/{name}.pth', f'{exp_outdir}/{name}_e{prev_epochs}.pth')
    
    # Copy exp dict file for convenient future reference and create exp outdir 
    if not os.path.exists(exp_outdir): 
        print(f'Creating experiment output dir {exp_outdir}')
        os.makedirs(exp_outdir)
    elif not test_only and not continue_train:
        print(f'Experiment output dir {exp_outdir} already exists - contents will be overwritten')
    print(f'Copying exp dict into {exp_outdir}exp_file.json')
    json.dump(d, open(f'{exp_outdir}/exp_file.json','w'))
    
    # Get data
    print(f"Loading data", flush=True)
    if 'pixel' not in d["dataset"]:
        im_size = d["img_size"]
        freq_filter = False if 'freq_filter' not in d.keys() else eval(d['freq_filter']) # backwards compatability 
        LI_in_input = False if 'LI_in_input' not in d.keys() else eval(d['LI_in_input']) # backwards compatability 
        train_ds = data_utils.dataset(dataset=d["dataset"], set='train', norm=d['normtype'], LI_in_input=LI_in_input, im_size=im_size, freq_filter=freq_filter)#, subset_frac=d['subset_frac']) 
        train_loader = DataLoader(train_ds, batch_size=d['batch_size'], pin_memory=True, shuffle=True)
        test_ds = data_utils.dataset(dataset=d["dataset"], set='val', norm=d['normtype'], LI_in_input=LI_in_input, im_size=im_size, freq_filter=freq_filter) # [11/02] CHANGE BACK TO NOT NORMALIZING IN LOADER, SO CAN SAVE UN-NORMALIZED [10/21] CHANGE TO NORMALIZE VAL SET IN LOADER (was norm=False)  
        test_loader = DataLoader(test_ds, batch_size=d['batch_size'], pin_memory=True, shuffle=False) # DONT SHUFFLE VAL SET
        #test_ds_nonnorm = data_utils.dataset(dataset=d["dataset"], set='val', norm=False, im_size=im_size, freq_filter=freq_filter) # [11/02] CHANGE BACK TO NOT NORMALIZING IN LOADER, SO CAN SAVE UN-NORMALIZED [10/21] CHANGE TO NORMALIZE VAL SET IN LOADER (was norm=False)  
        #test_loader_nonnorm = DataLoader(test_ds, batch_size=d['batch_size'], pin_memory=True, shuffle=False) # DONT SHUFFLE VAL SET        
        data_utils.check_inputs(train_ds, train_loader, savefig=False, name=name)
    else:
        train_ds = data_utils.pixel_dataset(dataset=d["dataset"], set='train')#, subset_frac=d['subset_frac']) 
        train_loader = DataLoader(train_ds, batch_size=d['batch_size'], pin_memory=True, shuffle=True)
        test_ds = data_utils.pixel_dataset(dataset=d["dataset"], set='val', norm=d['normtype']) 
        test_loader = DataLoader(test_ds, batch_size=d['batch_size'], pin_memory=True, shuffle=False) # DONT SHUFFLE VAL SET
        #test_ds_nonnorm = data_utils.pixel_dataset(dataset=d["dataset"], set='val', norm=False) 
        #test_loader_nonnorm = DataLoader(test_ds, batch_size=d['batch_size'], pin_memory=True, shuffle=False) # DONT SHUFFLE VAL SET

    # Specify device
    if gpu == 'True':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            raise ValueError('GPU specified but not available')
    else:   
        device = torch.device('cpu')

    # Define model (if continueing, load back in)
    print('Loading model', flush=True)
    only_centers = False
    only_outers = False
    if d['loss_name'] in ['CtrOnly_MSE','OtrOnly_MSE']:
        print(f'NOTE -  using {d["loss_name"]}, so will also enforce predicted images to be zero {"outside" if d["loss_name"] == "CtrOnly_MSE" else "inside"} of central region')
        if d['loss_name'] == 'CtrOnly_MSE': only_centers = True 
        if d['loss_name'] == 'OtrOnly_MSE': only_outers = True 
    xs0, ys0, _ = next(iter(train_loader)) # always the first one
    model = run_utils.get_model(d, xs0, device, only_centers, only_outers)
    if continue_train != 'False' and continue_train > 0:
        model.load_state_dict(torch.load(f'{exp_outdir}/{name}_e{prev_epochs}.pth', map_location=torch.device(device), weights_only=True))
    
    # Create outdir and train 
    predict_LI_diff = True if 'predict_LI_diff' in d.keys() and eval(d['predict_LI_diff']) else False
    if not eval(str(test_only)):

        # Train model all epochs
        optimizer = torch.optim.SGD(model.parameters(), lr=d["learning_rate"])
        train_losses = []
        val_losses = []
        if not continue_train:
            print(f"Training {name} (training on {device})", flush=True)
        else:
            print(f"Adding {add_epochs} of training time, starting at previous epoch {prev_epochs}")
        start_epoch = 0 if not continue_train else prev_epochs
        train_epochs = d['num_epochs'] if not continue_train else add_epochs 
        for epoch in range(train_epochs):
            
            # Train 
            epoch_num = start_epoch + epoch
            print(f'Epoch {epoch_num}', flush=True)
            ctr_wgt = 'NaN' if 'ctr_wgt' not in d.keys() else d['ctr_wgt']
            train_loss = run_utils.train_net(train_loader, model,  d['loss_name'], ctr_wgt, optimizer, predict_LI_diff=predict_LI_diff, device=device, save_dir=exp_outdir, epoch=epoch_num)
            train_losses.append(train_loss.detach().cpu().numpy()) 
            np.save(f'{exp_outdir}/train_losses_temp', train_losses) # save losses after each epoch in case of crash
            print('   Train loss: ', train_loss.detach().cpu().numpy())
            torch.save(model.state_dict(), f'{exp_outdir}/{name}_temp.pth') # save after each epoch in case of crash

            # Compute validation loss 
            shortts = True if 'shortts' in test_ds.x_sets [0] else False 
            val_loss = run_utils.validate(test_loader, model, d['loss_name'], ctr_wgt, shortts=shortts, predict_LI_diff=predict_LI_diff, device=device)
            val_losses.append(val_loss.detach().cpu().numpy()) 
            np.save(f'{exp_outdir}/val_losses_temp', val_losses) # save losses after each epoch in case of crash
            print('   Val loss: ', val_loss.detach().cpu().numpy())

        # Save model 
        torch.save(model.state_dict(), f'{exp_outdir}/{name}.pth')
        print(f'Saving trained model as {exp_outdir}/{name}.pth, and saving average losses', flush=True)
        
        # Save losses
        if continue_train:
            if os.path.exists(f'{exp_outdir}/val_losses'):
                prev_train_losses = np.load(f'{exp_outdir}/train_losses_e{prev_epochs}.npy')
                train_losses = np.concatenate((prev_train_losses, train_losses))
                prev_val_losses = np.load(f'{exp_outdir}/val_losses_e{prev_epochs}.npy')
                val_losses = np.concatenate((prev_val_losses, val_losses))
            else:
                prev_train_losses = np.load(f'{exp_outdir}/losses_e{prev_epochs}.npy')
                train_losses = np.concatenate((prev_train_losses, train_losses))                
        np.save(f'{exp_outdir}/train_losses', train_losses)
        np.save(f'{exp_outdir}/val_losses', val_losses)
        
    # Get un-normed val loader to save un-normed val images (loading here should save memory above)
    del train_ds, train_loader # this should help with memory, right?
    if 'pixel' not in d["dataset"]:
        im_size = d["img_size"]
        freq_filter = False if 'freq_filter' not in d.keys() else eval(d['freq_filter']) # backwards compatability 
        LI_in_input = False if 'LI_in_input' not in d.keys() else eval(d['LI_in_input']) # backwards compatability 
        test_ds_nonnorm = data_utils.dataset(dataset=d["dataset"], set='val', norm=False, im_size=im_size, LI_in_input=LI_in_input, freq_filter=freq_filter) # [11/02] CHANGE BACK TO NOT NORMALIZING IN LOADER, SO CAN SAVE UN-NORMALIZED [10/21] CHANGE TO NORMALIZE VAL SET IN LOADER (was norm=False)  
        test_loader_nonnorm = DataLoader(test_ds_nonnorm, batch_size=d['batch_size'], pin_memory=True, shuffle=False) # DONT SHUFFLE VAL SET        
    else:
        test_ds_nonnorm = data_utils.pixel_dataset(dataset=d["dataset"], set='val', norm=False) 
        test_loader_nonnorm = DataLoader(test_ds, batch_size=d['batch_size'], pin_memory=True, shuffle=False) # DONT SHUFFLE VAL SET
        
    # Ensure val loader in correct order
    X_nonnorm, y_nonnrom, _ = next(iter(test_loader_nonnorm)) # always the first one
    X_test = X_nonnorm[0,0,50,50]
    check_value = 5.0431 if d['img_size'] == 256 else 48.8071
    assert np.isclose(X_test, check_value , atol=0.01), f'Test value is {X_test} but should be {check_value}'

    # Load it back in and save results on test data 
    model = run_utils.get_model(d, xs0, device, only_centers, only_outers)
    model.load_state_dict(torch.load(f'{exp_outdir}/{name}.pth', map_location=torch.device('cpu')))
    model.eval()
    file_names = test_ds.x_sets if 'pixels' not in d['dataset'] else None
    run_utils.save_model_results(test_loader, test_loader_nonnorm, file_names=file_names, save_dir=f'{exp_outdir}/test_preds_scale', predict_LI_diff=predict_LI_diff, model=model, device=device)


if __name__ == "__main__":
    
    # Read in arguements
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--f", type=str, required=True)
    parser.add_argument("-gpu", "--gpu", type=str, required=True)
    parser.add_argument("-continue_train", "--continue_train", required=False, default=False)
    args = parser.parse_args()
    
    # Test gpu
    print(args.gpu)
    if args.gpu == 'True':
        if torch.cuda.is_available():
            print('GPU Available:', torch.cuda.is_available(), 'Device Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')
        else:
            raise ValueError('CUDA specified by cuda not available')
        
    
    # Iterate through experiments (or single experiment)
    with open(args.f) as file:
        d = json.load(file)
    t0 = datetime.now()
    verb = 'CONTINUEING' if eval(args.continue_train) > 0 else 'RUNNING'
    print(f'{verb} EXPERIMENT {d["name"]} \nstart time {t0}\nexp dict: {d}')
    run_model(d, args.gpu, args.continue_train)
    print(f'DONE')
    dt = datetime.now() - t0
    print(f'FINISHED EXPERIMENT (took {int(dt.total_seconds() / 60)} minutes)')


# python run_model.py -f ../model_runs/UNet40n/exp_file.json -gpu False -continue_train False
# python run_model.py -f exp_todo/exp_file_UNet_0.json -c False
    