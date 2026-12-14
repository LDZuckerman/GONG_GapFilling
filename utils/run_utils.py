import numpy as np
import cv2
import scipy.ndimage as sndi
import os
import torch.nn as nn
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import pandas as pd
import json, pickle
try:
    import models, loss_funcs, plot_utils, eval_utils
except ModuleNotFoundError:
    from utils import models, loss_funcs, plot_utils, eval_utils
    

def train_net(loader, model, loss_name, ctr_wgt, optimizer, device, predict_LI_diff=False, save_examples=True, save_dir=None, epoch=None):
    '''
    Train supervised model for one epoch
    '''
    
    # Set model to train
    model.train()
    
    # Train on each batch in train loader
    k = 0
    batch_size = next(iter(loader))[0].shape[0] # always the first one
    tot_epoch_loss = 0
    for data, targets, gap_idxs in loader: #batch_idx, (data, targets) in enumerate(loop):
          
        # Set data to be on correct device
        data = data.float().to(device)
        targets = targets.float().to(device)
        
        # Forward
        predictions = model(data)
        
        # Check for REALLY bad results (something going wrong)
        if torch.isnan(predictions).any():
            raise ValueError(f'Batch {k}: Predictions have become NaN. Loss on last batch was {loss}') 
        if not torch.isfinite(predictions).all():
            raise ValueError(f'Batch {k}: Predictions have become infinite. Loss on last batch was {loss}') 
        if torch.min(predictions) == torch.max(predictions):
            raise ValueError(f'Batch {k}: Predictions have become entirely flat. Loss on last batch was {loss}') 
            
        # If predict_LI_diff, set targets to error in LI
        if predict_LI_diff:
            li_predictions = data.clone().detach()
            for batch_idx in range(data.shape[0]):
                li_pred = eval_utils.get_li_pred(data[batch_idx,:,:,:].detach().cpu().numpy(), gap_idxs)
                li_predictions[batch_idx,:,:,:] = torch.tensor(li_pred).to(device)   
            li_error = targets - li_predictions
            targets = li_error 
  
        # Compute loss
        loss_func = getattr(loss_funcs, loss_name) # e.g. nn.MSELoss()
        if loss_name == 'MSE':
            loss = loss_func(predictions, targets, gap_idxs) 
        elif loss_name in ['Selected_MSE', 'Tuned_MSE', 'Selected_SSI', 'Selected_MSE_1D', 'CtrOnly_MSE']:
            loss = loss_func(predictions, targets, data, gap_idxs) 
        elif loss_name in ['OtrOnly_MSE']:
            loss = loss_func(predictions,targets, data, gap_idxs, device) 
        elif loss_name in ['Regional_MSE', 'Gradational_MSE']:
            loss = loss_func(predictions, targets, data, gap_idxs, ctr_wgt, device) 
        elif loss_name in ['Regional_MSE', 'Gradational_MSE']:
            loss = loss_func(predictions, targets, data, gap_idxs, ctr_wgt, device) 
        else:
            raise ValueError(f'Loss "{loss_name}" not recognized')
        tot_epoch_loss += loss
            
        # Step everything 
        loss.backward() 
        optimizer.step() 
        optimizer.zero_grad()     
        k += 1

    # Plot examples from last batch 
    if save_examples and data.dim() == 4: 
        plot_utils.plot_epoch_examples(data, torch.tensor(targets), torch.tensor(predictions), gap_idxs, save_dir, epoch) # data, targets will be those loaded from last batch 
 
    return tot_epoch_loss/len(loader) # [10/21] return average loss over all batches, not just loss on last batch



def validate(val_loader, model, loss_name, ctr_wgt, shortts=False, predict_LI_diff=False, device='cpu'):
    '''
    Train supervised model for one epoch
    Pass in val loader with normalized data
    '''

    # Set model to eval
    model.eval()
 
    # Loop over each batch in val loader and compute loss on results
    with torch.no_grad():
        i = 0
        tot_loss = 0
        for dat in val_loader:

            # Get inputs and target
            if shortts:
                X, y, X_og, y_og, X_longts, y_longts, gap_idxs = dat
                X, y, X_og, y_og, X_longts, y_longts = X.to(device), y.to(device), X_og.to(device), y_og.to(device), X_longts.to(device), y_longts.to(device)
            else:
                X, y, gap_idxs = dat
                X, y = X.to(device), y.to(device)

            # If this is an LI-err predicting model, subtract the LI from y in order to get the target used in training 
            if predict_LI_diff:
                li_predictions = X.clone().detach()
                for batch_idx in range(X.shape[0]):
                    li_pred = eval_utils.get_li_pred(X[batch_idx,:,:,:].detach().cpu().numpy(), gap_idxs)
                    li_predictions[batch_idx,:,:,:] = torch.tensor(li_pred).to(device)   
                li_error = y - li_predictions
                y= li_error 

            # Get model predictions
            predictions = model(X)

            # Compute loss
            loss_func = getattr(loss_funcs, loss_name) # e.g. nn.MSELoss()
            if loss_name == 'MSE':
                loss = loss_func(predictions, y, gap_idxs) 
            elif loss_name in ['Selected_MSE', 'Tuned_MSE', 'Selected_SSI', 'Selected_MSE_1D', 'CtrOnly_MSE']:
                loss = loss_func(predictions, y, X, gap_idxs) 
            elif loss_name in ['OtrOnly_MSE']:
                loss = loss_func(predictions, y, X, gap_idxs, device) 
            elif loss_name in ['Regional_MSE', 'Gradational_MSE']:
                loss = loss_func(predictions, y, X, gap_idxs, ctr_wgt, device) 
            elif loss_name in ['Regional_MSE', 'Gradational_MSE']:
                loss = loss_func(predictions, y, X, gap_idxs, ctr_wgt, device) 
            else:
                raise ValueError(f'Loss "{loss_name}" not recognized')
            tot_loss += loss.detach()

    return tot_loss/len(val_loader) 


# def validate(val_loader, model,loss_name, ctr_wgt, shortts=False, predict_LI_diff=False, device='cpu'):
#     '''
#     Run each validation obs through model, compute val loss
#     Similar to save_model_results(), but instead of saving results, just compute loss
#     NOTE: To be compatible with save_model_results(), there will be un-normalized data in loader
#         - So must loop over batch, isntead of processing as in train_net()
#     NOTE: Loss is allways computed on the thing actually predicted by the model
#         - For LI-err predicting models, loss is computed between pred and y - LI
#         - For short-ts predicting models, loss is computed between pred and shortt-TS y
#     '''
    
#     # Set model to eval
#     model.eval()
 
#     # Loop over each batch in val loader and compute loss on results
#     i = 0
#     tot_loss = 0
#     for dat in val_loader:
        
#         # Get inputs and target
#         if shortts:
#             X, y, X_og, y_og, X_longts, y_longts = dat
#             X, y, X_og, y_og, X_longts, y_longts = X.to(device), y.to(device), X_og.to(device), y_og.to(device), X_longts.to(device), y_longts.to(device)
#         else:
#             X, y = dat
#             X, y = X.to(device), y.to(device)
            
#         # If this is an LI-err predicting model, subtract the LI from y in order to get the target used in training 
#         if predict_LI_diff:
#             li_predictions = X.clone().detach()
#             for batch_idx in range(X.shape[0]):
#                 li_pred = eval_utils.get_li_pred(X[batch_idx,:,:,:].detach().cpu().numpy())
#                 li_predictions[batch_idx,:,:,:] = torch.tensor(li_pred).to(device)   
#             li_error = targets - li_predictions
#             y = li_error 

#         # Loop over each image-set in batch, get model preds, save
#         if X.shape[1] > 1: # if not pixel-wise 
#             batch_loss = 0
#             for j in range(X.shape[0]): # loop over j in batch
                
#                 # Pass inputs for just this batch to model, then re-scale predictions
#                 X_min = torch.min(X[j][~torch.isnan(X[j])])
#                 X_max = torch.max(X[j][~torch.isnan(X[j])])
#                 X_norm = (X[j] - X_min) / (X_max - X_min)
#                 #gap_idxs = np.where(np.sum(X[j].cpu().detach().numpy(), axis=(1,2)) == 0)[0] # compute on un-normalized, so should be zeros in gaps still
#                 #X_norm[gap_idxs,:,:] = 0   # add gaps back in (for consistency) 
#                 X_norm = torch.unsqueeze(X_norm, dim=0) # add "batch" dim back in
#                 preds_norm = model(X_norm.float()) # .cpu().detach()
#                 preds = preds_norm * (X_max - X_min) + X_max # re-scale    

#                 # Compute loss
#                 targets = torch.unsqueeze(y[j], dim=0)
#                 data = torch.unsqueeze(X_norm, dim=0)
#                 loss_func = getattr(loss_funcs, loss_name) # e.g. nn.MSELoss()
#                 if loss_name == 'MSE':
#                     loss = loss_func(preds, targets) 
#                 elif loss_name in ['Selected_MSE', 'Tuned_MSE', 'Selected_SSI', 'Selected_MSE_1D', 'CtrOnly_MSE', 'OtrOnly_MSE']:
#                     loss = loss_func(preds, targets, X_norm) 
#                 elif loss_name in ['Regional_MSE', 'Gradational_MSE']:
#                     loss = loss_func(preds, targets, X_norm, ctr_wgt, device) 
#                 elif loss_name in ['Regional_MSE', 'Gradational_MSE']:
#                     loss = loss_func(preds, targets, X_norm, ctr_wgt, device) 
#                 else:
#                     raise ValueError(f'Loss "{loss_name}" not recognized')
#                 batch_loss += loss
            
#             # Add batch_loss to tot_loss
#             tot_loss += batch_loss/X.shape[0]
    
#     return tot_loss/len(loader)
    

def save_model_results(val_loader, val_loader_nonnorm, file_names, save_dir, model, predict_LI_diff=False, device='cpu', prnt=True):
    '''
    Run each validation obs through model, save results
    Pass in two loaders - one with normalized and one with unnormalized val data so that we can get preds with normalized data but still save with true ranges
        - Still loop over batch, but just for saving images; compute predictions outside loop
    '''
    
    # Make dir
    if prnt: print(f'Loading model back in, saving results on validation data in {save_dir}')
    if os.path.exists(save_dir) == False: 
        os.mkdir(save_dir)
        
    # Initialize starttimes dict and gap_idxs dict
    if file_names != None:
        assert len(file_names) == len(val_loader.dataset), f'len(filenames) = {len(file_names)} but there are {len(val_loader.dataset)} obs in val loader'
        starttimes = [f[f.find('/')+1:f.find('_to')] for f in file_names] 
        starttimes_dict = {}
    gapidxs_dict = {}
    
    # Loop over each batch in val loader and get results
    with torch.no_grad():
        i = 0
        val_iter = iter(val_loader)
        val_iter_nonnorm = iter(val_loader_nonnorm)
        for k in range(len(val_loader)):

            # Set shorrts 
            shortts = True if 'shortts' in file_names[0] else False

            # Get normalized inputs and targets (to pass to model)
            dat = next(val_iter)
            if shortts:
                X, y, X_og, y_og, X_longts, y_longts, gap_idxs = dat
                X, y, X_og, y_og, X_longts, y_longts = X.to(device), y.to(device), X_og.to(device), y_og.to(device), X_longts.to(device), y_longts.to(device)
            else:
                X, y, gap_idxs = dat
                X, y = X.to(device), y.to(device)

            # Get non-normalized inputs and targets (so we can save in the original ranges)
            dat_nonnorm = next(val_iter_nonnorm)
            if shortts:
                X_nonnorm, y_nonnorm, X_og_nonnorm, y_og_nonnorm, X_longts_nonnorm, y_longts_nonnorm, gap_idxs = dat_nonnorm
                X_nonnorm, y_nonnorm, X_og_nonnorm, y_og_nonnorm, X_longts_nonnorm, y_longts_nonnorm = X_nonnorm.to(device), y_nonnorm.to(device), X_og_nonnorm.to(device), y_og_nonnorm.to(device), X_longts_nonnorm.to(device), y_longts_nonnorm.to(device)
            else:
                X_nonnorm, y_nonnorm, gap_idxs = dat_nonnorm
                X_nonnorm, y_nonnorm = X_nonnorm.to(device), y_nonnorm.to(device)

            # Pass inputs to model, re-scale predictions
            preds_norm = model(X)
            preds_nonnorm = preds_norm * (torch.max(X[~torch.isnan(X_nonnorm)]) - torch.min(X[~torch.isnan(X_nonnorm)])) + torch.min(X[~torch.isnan(X_nonnorm)]) # re-scale 

            # Loop over each image-set in batch, save re-scaled preds and non-normalized inputs and trues
            if X.shape[1] > 1: # if not pixel-wise 
                for j in range(X.shape[0]): # loop over j in batch

                    # If there is only 1 obs in the batch, then for some reason X[j=0] has shape (1,N_t,N_pix,N_pix) instead of (N_t,N_pix,N_pix)
                    if np.shape(preds_nonnorm)[0] == 1:
                        X_nonnorm[j] = torch.squeeze(X_nonnorm[j])
                        y_nonnorm[j] = torch.squeeze(y_nonnorm[j])
                        preds_nonnorm[j] = torch.squeeze(preds_nonnorm[j])

                    # Save inputs, predictions, and trues [NOTE: saving the short-TS preds for short-TS models and the li-error preds for li-error models]
                    shortts_str = '_shortts' if shortts else ''
                    li_err_str = '_lierr' if predict_LI_diff else ''
                    # assert len(np.where(np.sum(X_nonnorm[j].cpu().detach().numpy(), axis=(1,2)) == 0)[0]) > 0, 'Input to be saved has no gaps'
                    # assert len(np.where(np.max(X_nonnorm[j].cpu().numpy(), axis=(1,2)) == np.min(X_nonnorm[j].cpu().numpy(), axis=(1,2)))[0]) > 0, 'Input to be saved has no gaps'
                    np.save(f'{save_dir}/x{shortts_str}_{i}', X_nonnorm[j].cpu().detach().numpy()) 
                    np.save(f'{save_dir}/true{shortts_str}_{i}', y_nonnorm[j].cpu().detach().numpy()) # for LI-err predicting models, didnt modify data in loaders so this is still the regular true
                    np.save(f'{save_dir}/pred{shortts_str}{li_err_str}_{i}', preds_nonnorm[j].cpu().detach().numpy()) # For LI-err predicting models, the only change in the saved filenames should be for the preds, which are now the LI error preds

                    # If short-timescale-only model, save full and long-ts-only inputs and trues too
                    if shortts:
                        # assert len(np.where(np.sum(X_og_nonnorm[j].cpu().detach().numpy(), axis=(1,2)) == 0)[0]) > 0, 'Input to be saved has no gaps'
                        np.save(f'{save_dir}/x_{i}', X_og_nonnorm[j].cpu().detach().numpy())    
                        np.save(f'{save_dir}/true_{i}', np.array(y_og_nonnorm[j].cpu()))
                        np.save(f'{save_dir}/x_longts_{i}', X_longts_nonnorm[j].cpu().detach().numpy())
                        np.save(f'{save_dir}/true_longts_{i}', np.array(y_longts_nonnorm[j]))

                    # If this is a model trained to predict the error in the linear interpolation, save what the final predicted values would be by adding in the LI predictions
                    if predict_LI_diff:
                        li_pred =  eval_utils.get_li_pred(X_nonnorm[j].cpu().detach().numpy(), gap_idxs) # get the predictions of linear interp; this should allways be on the true scale, since the input X is un-normalized
                        pred_full = li_pred + preds_nonnorm[j].cpu().detach().numpy()
                        np.save(f'{save_dir}/pred_{i}', np.array(pred_full))

                    # Save start times
                    if file_names != None:
                        starttimes_dict[i] = starttimes[i]
                         
                    # Save the gap idxs for this set
                    gapidxs_dict[i] = gap_idxs[j,:] # gap_idxs should have shape [N_batch, N_timesteps]
                    
                    i += 1  

            # If pixel-wise
            else:
                np.save(f'{save_dir}/x_{i}', X_nonnorm.cpu().detach().numpy())
                np.save(f'{save_dir}/true_{i}', np.array(y_nonnorm))
                np.save(f'{save_dir}/pred_{i}', np.array(preds_nonnorm))
                i += 1 
                
    # Save start times dict and gap idxs dict
    if file_names != None:
        pickle.dump(starttimes_dict, open(f'{save_dir}/starttimes.pkl','wb')) 
    print(len(gapidxs_dict))
    pickle.dump(gapidxs_dict, open(f'{save_dir}/gapidxs.pkl','wb')) 
    
        
def save_combined_model_results(val_loader, val_loader_nonnorm, starttimes_dict, shortts, save_dir, model1, model2, r0, predict_LI_diff=False, device='cpu', prnt=True):
    '''
    Run each validation obs through two models, combined (use one for center, one for outside), and save results
    For smooth stitching, use weighting function for pixels directly on either side of radius boundary
    NOTE: Expects un-normalized data in loader, so that we can save images with their original value ranges
    '''
    print('WARNING! WARNING! SHOULD UNCOMMENT LINE 381 BELOW, WHICH I COMMENTED FOR DEBUGGING')
    
    # Make dir
    if prnt: print(f'Saving results on validation data for combined model in {save_dir}')
    if os.path.exists(save_dir) == False: 
        os.makedirs(save_dir)
    
    # Loop over val loader and get results
    i = 0
    with torch.no_grad():
        val_iter = iter(val_loader)
        val_iter_nonnorm = iter(val_loader_nonnorm)
        for k in range(len(val_loader)):

            # # Get inputs and target
            # X, y = X.to(device), y.to(device)
            # if torch.is_tensor(y):
            #     y = y.cpu().detach().numpy()
            #   
            # # Normalized inputs to model
            # X_min = float(torch.min(X))
            # X_max = float(torch.max(X))
            # X_norm = (X - X_min) / (X_max - X_min)

            # Get normalized inputs and targets to pass to model
            dat = next(val_iter)
            if shortts:
                X, y, X_og, y_og, X_longts, y_longts, gap_idxs = dat
                X, y, X_og, y_og, X_longts, y_longts = X.to(device), y.to(device), X_og.to(device), y_og.to(device), X_longts.to(device), y_longts.to(device)
            else:
                X, y, gap_idxs = dat
                X, y = X.to(device), y.to(device)

            # Get non-normalized inputs and targets so we can save in the original ranges
            dat_nonnorm = next(val_iter_nonnorm)
            if shortts:
                X_nonnorm, y_nonnorm, X_og_nonnorm, y_og_nonnorm, X_longts_nonnorm, y_longts_nonnorm, gap_idxs = dat_nonnorm
                X_nonnorm, y_nonnorm, X_og_nonnorm, y_og_nonnorm, X_longts_nonnorm, y_longts_nonnorm = X_nonnorm.to(device), y_nonnorm.to(device), X_og_nonnorm.to(device), y_og_nonnorm.to(device), X_longts_nonnorm.to(device), y_longts_nonnorm.to(device)
            else:
                X_nonnorm, y_nonnorm, gap_idxs = dat
                X_nonnorm, y_nonnorm = X_nonnorm.to(device), y_nonnorm.to(device)

            # # Get results of both models
            # preds1_norm = model1(X_norm).cpu().detach().numpy() # for the outside
            # preds2_norm = model2(X_norm).cpu().detach().numpy() # for the inside
            preds1_norm = model1(X) # for the outside
            preds1_nonnorm = preds1_norm * (torch.max(X[~torch.isnan(X_nonnorm)]) - torch.min(X[~torch.isnan(X_nonnorm)])) + torch.min(X[~torch.isnan(X_nonnorm)]) # re-scale 
            preds2_norm = model2(X) # for the inside
            preds2_nonnorm = preds2_norm * (torch.max(X[~torch.isnan(X_nonnorm)]) - torch.min(X[~torch.isnan(X_nonnorm)])) + torch.min(X[~torch.isnan(X_nonnorm)]) # re-scale 

            # Save preds
            for j in range(np.shape(preds1_norm)[0]): # loop over batch dim

                preds1_nonnorm_use = preds1_nonnorm[j].detach().numpy()
                preds2_nonnorm_use = preds2_nonnorm[j].detach().numpy()

                # Combine together
                n_pix = preds1_nonnorm_use.shape[-1]
                xx, yy = np.meshgrid(np.linspace(0, n_pix-1, n_pix), np.linspace(0, n_pix-1, n_pix), indexing='ij')
                ctr_x, ctr_y = n_pix/2, n_pix/2
                r = np.sqrt(((xx-ctr_x)**2 + (yy-ctr_y)**2))
                preds_nonnorm = np.where(r < r0, preds2_nonnorm_use, preds1_nonnorm_use) 

                # For smooth stitching, "blur" around r0 by using a wieghted average
                #preds_nonnorm = np.where((r0-2 < r) & (r < r0+2), ((r-r0+2)/4)*preds1_nonnorm_use + (1-((r-r0+2)/4))*preds2_nonnorm_use, preds_nonnorm) # (r-r0+2)/4 -> 0 at r0-2 and 1 at r0+2

                # # Save
                # np.save(f'{save_dir}/x_{i}', X[j].cpu().detach().numpy())
                # np.save(f'{save_dir}/true_{i}', np.array(y[j]))
                # np.save(f'{save_dir}/pred_{i}', np.array(preds))
                # starttimes_dict[i] = starttimes[i]
                # i += 1    

                # Save inputs, predictions, and trues [NOTE: saving the short-TS preds for short-TS models and the li-error preds for li-error models]
                shortts_str = '_shortts' if shortts else ''
                li_err_str = '_lierr' if predict_LI_diff else ''
                assert len(np.where(np.max(X_nonnorm[j].cpu().numpy(), axis=(1,2)) == np.min(X_nonnorm[j].cpu().numpy(), axis=(1,2)))[0]) > 0, 'Input to be saved has no gaps'
                np.save(f'{save_dir}/x{shortts_str}_{i}', X_nonnorm[j].cpu().detach().numpy()) 
                np.save(f'{save_dir}/true{shortts_str}_{i}', y_nonnorm[j].cpu().detach().numpy()) # for LI-err predicting models, didnt modify data in loaders so this is still the regular true
                np.save(f'{save_dir}/pred{shortts_str}{li_err_str}_{i}', preds_nonnorm[j]) # For LI-err predicting models, the only change in the saved filenames should be for the preds, which are now the LI error preds

                # If short-timescale-only model, save full and long-ts-only inputs and trues too
                if shortts:
                    assert len(np.where(np.sum(X_og_nonnorm[j].cpu().detach().numpy(), axis=(1,2)) == 0)[0]) > 0, 'Input to be saved has no gaps'
                    np.save(f'{save_dir}/x_{i}', X_og_nonnorm[j].cpu().detach().numpy())    
                    np.save(f'{save_dir}/true_{i}', np.array(y_og_nonnorm[j].cpu()))
                    np.save(f'{save_dir}/x_longts_{i}', X_longts_nonnorm[j].cpu().detach().numpy())
                    np.save(f'{save_dir}/true_longts_{i}', np.array(y_longts_nonnorm[j]))

                # If this is a model trained to predict the error in the linear interpolation, save what the final predicted values would be by adding in the LI predictions
                if predict_LI_diff:
                    li_pred =  eval_utils.get_li_pred(X_nonnorm[j].cpu().detach().numpy(), gap_idxs) # get the predictions of linear interp; this should allways be on the true scale, since the input X is un-normalized
                    pred_full = li_pred + preds_nonnorm[j]
                    np.save(f'{save_dir}/pred_{i}', np.array(pred_full))

                print(f'Saved {i}/{len(val_loader)*np.shape(preds1_norm)[0]}', end='\r')
                i+=1

    # Save start times dict
    pickle.dump(starttimes_dict, open(f'{save_dir}/starttimes.pkl','wb')) # Already saved, just transfered previous models
    
    
    
def get_model(d, xs0, device, only_centers, only_outers):
    '''
    Helper function to return model 
    '''
    
    if d['model_name'] == 'SimpleCNN':
        hidden_channels = [64, 128, 256, 512] if 'hidden_channels' not in d.keys() else d['hidden_channels']
        model = models.SimpleCNN(len_set=xs0.shape[1], k_size=d['kernel_size'], hidden_channels=hidden_channels, padding_mode=d['padding_mode']).to(device)
    elif d['model_name'] == 'SimpleRNN':
        hidden_channels = [64, 128, 256, 512] if 'hidden_channels' not in d.keys() else d['hidden_channels']
        model = models.SimpleRNN(n_pix=xs0.shape[2], hidden_channels=hidden_channels, num_layers=2).to(device)
    elif d['model_name'] == 'UNet':
        convblock_depth = 2 if 'convblock_depth' not in d.keys() else d['convblock_depth']
        hidden_channels = [64, 128, 256, 512] if 'hidden_channels' not in d.keys() else d['hidden_channels']
        model = models.UNet(len_set=xs0.shape[1], convblock_depth=convblock_depth, hidden_channels=hidden_channels).to(device)
    elif d['model_name'] == 'UNet2':
        convblock_depth = 2 if 'convblock_depth' not in d.keys() else d['convblock_depth']
        hidden_channels = [64, 128, 256, 512] if 'hidden_channels' not in d.keys() else d['hidden_channels']
        model = models.UNet2(len_set=xs0.shape[1], convblock_depth=convblock_depth, hidden_channels=hidden_channels).to(device)
    elif d['model_name'] == 'UNet_n':
        convblock_depth = 2 if 'convblock_depth' not in d.keys() else d['convblock_depth']
        hidden_channels = [64, 128, 256, 512] if 'hidden_channels' not in d.keys() else d['hidden_channels']
        model = models.UNet_n(len_set=xs0.shape[1], convblock_depth=convblock_depth, hidden_channels=hidden_channels, only_centers=only_centers, only_outers=only_outers).to(device)
    elif d['model_name'] == 'BRITS_mod':
        model = models.BRITS_mod(rnn_hid_size=d['rnn_hid_size'], seq_len=d['seq_len']).to(device)
    elif d['model_name'] == 'CNN1D':
        model = models.CNN1D(len_set=xs0.shape[1]).to(device)
    elif d['model_name'] == 'UNet1D':
        model = models.UNet1D().to(device)
    elif d['model_name'] == 'CRNN_AE':
        hidden_channels = [64, 128, 256, 512] if 'hidden_channels' not in d.keys() else d['hidden_channels']
        model = models.CRNN_AE(hidden_channels=hidden_channels, img_size=d['img_size']).to(device)
    # elif d['model_name'] == 'CRNN_AE':
    #     model = models.CRNN_AE().to(device)
    elif d['model_name'] == 'CLSTM_AE':
        hidden_channels = [64, 128, 256, 512] if 'hidden_channels' not in d.keys() else d['hidden_channels']
        model = models.CLSTM_AE(hidden_channels=hidden_channels, img_size=d['img_size']).to(device)
    
    else:
        raise ValueError(f'Model name {d["model_name"]} not recognized in run_utils.get_model')

    return model



# def save_model_results(val_loader, file_names, save_dir, model, predict_LI_diff=False, device='cpu', prnt=True):
#     '''
#     Run each validation obs through model, save results
#         NOTE: Expects un-normalized data in loader, so that we can save images with their original value ranges
#     '''
    
#     # Make dir
#     if prnt: print(f'Loading model back in, saving results on validation data in {save_dir}')
#     if os.path.exists(save_dir) == False: 
#         os.mkdir(save_dir)
        
#     # Load file names
#     if file_names != None:
#         starttimes = [f[f.find('/')+1:f.find('_to')] for f in file_names] 
#         starttimes_dict = {}
    
#     # Loop over each batch in val loader and get results
#     i = 0
#     for dat in val_loader:
        
#         # Get inputs and target
#         shortts = True if 'shortts' in file_names[0] else False
#         if shortts:
#             X, y, X_og, y_og, X_longts, y_longts = dat
#             X, y, X_og, y_og, X_longts, y_longts = X.to(device), y.to(device), X_og.to(device), y_og.to(device), X_longts.to(device), y_longts.to(device)
#         else:
#             X, y = dat
#             X, y = X.to(device), y.to(device)

#         # # Pass inputs to model, re-scale predictions
#         # X_norm = (X - torch.min(X[~torch.isnan(X)])) / (torch.max(X[~torch.isnan(X)]) - torch.min(X[~torch.isnan(X)]))
#         # preds_norm = model(X_norm).cpu().detach()
#         # preds = preds_norm * (torch.max(X[~torch.isnan(X)]) - torch.min(X[~torch.isnan(X)])) + torch.min(X[~torch.isnan(X)]) # re-scale 
        
#         # Loop over each image-set in batch, get model preds, save
#         if X.shape[1] > 1: # if not pixel-wise 
#             for j in range(X.shape[0]): # loop over j in batch
                
#                 # Pass inputs for just this batch to model, then re-scale predictions
#                 X_min = torch.min(X[j][~torch.isnan(X[j])])
#                 X_max = torch.max(X[j][~torch.isnan(X[j])])
#                 X_norm = (X[j] - X_min) / (X_max - X_min)
#                 #gap_idxs = np.where(np.sum(X[j].cpu().detach().numpy(), axis=(1,2)) == 0)[0] # compute on un-normalized, so should be zeros in gaps still
#                 #X_norm[gap_idxs,:,:] = 0   # add gaps back in (for consistency) 
#                 X_norm = torch.unsqueeze(X_norm, dim=0) # add "batch" dim back in
#                 preds_norm = model(X_norm.float()) # .cpu().detach()
#                 preds = preds_norm * (X_max - X_min) + X_max # re-scale    
#                 preds = torch.squeeze(preds) # remove "batch" dim
                
#                 # # If there is only 1 obs in the batch, then for some reason X[j=0] has shape (1,N_t,N_pix,N_pix) instead of (N_t,N_pix,N_pix)
#                 # if np.shape(preds)[0] == 1:
#                 #     X[j] = torch.squeeze(X[j])
#                 #     y[j] = torch.squeeze(y[j])
#                 #     preds[j] = torch.squeeze(preds[j])

#                 # # Save inputs, predictions, and trues
#                 # shortts_str = '_shortts' if shortts else ''
#                 # np.save(f'{save_dir}/x{shortts_str}_{i}', X[j].detach().numpy())
#                 # np.save(f'{save_dir}/true{shortts_str}_{i}', y[j].detach().numpy())
#                 # np.save(f'{save_dir}/pred{shortts_str}_{i}', preds[j].detach().numpy())
                
#                 # Save inputs, predictions, and trues [NOTE: saving the short-TS preds for short-TS models and the li-error preds for li-error models]
#                 shortts_str = '_shortts' if shortts else ''
#                 li_err_str = '_lierr' if predict_LI_diff else ''
#                 assert len(np.where(np.sum(X[j].cpu().detach().numpy(), axis=(1,2)) == 0)[0]) > 0, 'Input to be saved has no gaps'
#                 np.save(f'{save_dir}/x{shortts_str}_{i}', X[j].cpu().detach().numpy()) 
#                 np.save(f'{save_dir}/true{shortts_str}_{i}', y[j].cpu().detach().numpy()) # for LI-err predicting models, didnt modify data in loaders so this is still the regular true
#                 np.save(f'{save_dir}/pred{shortts_str}{li_err_str}_{i}', preds.cpu().detach().numpy()) # For LI-err predicting models, the only change in the saved filenames should be for the preds, which are now the LI error preds
                
#                 # If short-timescale-only model, save full and long-ts-only inputs and trues too
#                 if shortts:
#                     assert len(np.where(np.sum(X_og[j].cpu().detach().numpy(), axis=(1,2)) == 0)[0]) > 0, 'Input to be saved has no gaps'
#                     np.save(f'{save_dir}/x_{i}', X_og[j].cpu().detach().numpy())    
#                     np.save(f'{save_dir}/true_{i}', np.array(y_og[j].cpu()))
#                     np.save(f'{save_dir}/x_longts_{i}', X_longts[j].cpu().detach().numpy())
#                     np.save(f'{save_dir}/true_longts_{i}', np.array(y_longts[j]))
                    
#                 # If this is a model trained to predict the error in the linear interpolation, save what the final predicted values would be by adding in the LI predictions
#                 if predict_LI_diff:
#                     li_pred =  eval_utils.get_li_pred(X[j].cpu().detach().numpy()) # get the predictions of linear interp; this should allways be on the true scale, since the input X is un-normalized
#                     pred_full = li_pred + preds.cpu().detach().numpy()
#                     np.save(f'{save_dir}/pred_{i}', np.array(pred_full))
                    
#                 # Save start times
#                 if file_names != None:
#                     starttimes_dict[i] = starttimes[i]
#                 i += 1  
       
#         # If pixel-wise
#         else:
#             np.save(f'{save_dir}/x_{i}', X.cpu().detach().numpy())
#             np.save(f'{save_dir}/true_{i}', np.array(y))
#             np.save(f'{save_dir}/pred_{i}', np.array(preds))
#             i += 1 
            
            
#     # Save start times dict
#     if file_names != None:
#         pickle.dump(starttimes_dict, open(f'{save_dir}/starttimes.pkl','wb'))
