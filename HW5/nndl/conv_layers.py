import numpy as np
from nndl.layers import *
import pdb

""" 
This code was originally written for CS 231n at Stanford University
(cs231n.stanford.edu).  It has been modified in various areas for use in the
ECE 239AS class at UCLA.  This includes the descriptions of what code to
implement as well as some slight potential changes in variable names to be
consistent with class nomenclature.  We thank Justin Johnson & Serena Yeung for
permission to use this code.  To see the original version, please visit
cs231n.stanford.edu.  
"""

def conv_forward_naive(x, w, b, conv_param):
  """
  A naive implementation of the forward pass for a convolutional layer.

  The input consists of N data points, each with C channels, height H and width
  W. We convolve each input with F different filters, where each filter spans
  all C channels and has height HH and width HH.

  Input:
  - x: Input data of shape (N, C, H, W)
  - w: Filter weights of shape (F, C, HH, WW)
  - b: Biases, of shape (F,)
  - conv_param: A dictionary with the following keys:
    - 'stride': The number of pixels between adjacent receptive fields in the
      horizontal and vertical directions.
    - 'pad': The number of pixels that will be used to zero-pad the input.

  Returns a tuple of:
  - out: Output data, of shape (N, F, H', W') where H' and W' are given by
    H' = 1 + (H + 2 * pad - HH) / stride
    W' = 1 + (W + 2 * pad - WW) / stride
  - cache: (x, w, b, conv_param)
  """
  out = None
  pad = conv_param['pad']
  stride = conv_param['stride']

  # ================================================================ #
  # YOUR CODE HERE:
  #   Implement the forward pass of a convolutional neural network.
  #   Store the output as 'out'.
  #   Hint: to pad the array, you can use the function np.pad.
  # ================================================================ #
  N, C, H, W = x.shape
  F, _, HH, WW = w.shape
    
  H_out = 1 + (H + 2 * pad - HH) // stride
  W_out = 1 + (W + 2 * pad - WW) // stride
    
  # Pad input
  x_padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant', constant_values=0)
    
  # Initialize output
  out = np.zeros((N, F, H_out, W_out))
    
  for n in range(N):  # Iterate over batch
    for f in range(F):  # Iterate over filters
      for i in range(H_out):  # Iterate over height dimension
        for j in range(W_out):  # Iterate over width dimension
          h_start = i * stride
          h_end = h_start + HH
          w_start = j * stride
          w_end = w_start + WW
                    
          out[n, f, i, j] = np.sum(x_padded[n, :, h_start:h_end, w_start:w_end] * w[f]) + b[f]
    
  

  # ================================================================ #
  # END YOUR CODE HERE
  # ================================================================ #
    
  cache = (x, w, b, conv_param)
  return out, cache


def conv_backward_naive(dout, cache):
  """
  A naive implementation of the backward pass for a convolutional layer.

  Inputs:
  - dout: Upstream derivatives.
  - cache: A tuple of (x, w, b, conv_param) as in conv_forward_naive

  Returns a tuple of:
  - dx: Gradient with respect to x
  - dw: Gradient with respect to w
  - db: Gradient with respect to b
  """
  dx, dw, db = None, None, None

  N, F, out_height, out_width = dout.shape
  x, w, b, conv_param = cache
  
  stride, pad = [conv_param['stride'], conv_param['pad']]
  xpad = np.pad(x, ((0,0), (0,0), (pad,pad), (pad,pad)), mode='constant')
  num_filts, _, f_height, f_width = w.shape

  # ================================================================ #
  # YOUR CODE HERE:
  #   Implement the backward pass of a convolutional neural network.
  #   Calculate the gradients: dx, dw, and db.
  # ================================================================ #
  N, F, out_height, out_width = dout.shape
  x, w, b, conv_param = cache
    
  stride, pad = [conv_param['stride'], conv_param['pad']]
  xpad = np.pad(x, ((0,0), (0,0), (pad,pad), (pad,pad)), mode='constant')
  dx = np.zeros_like(xpad)
  dw = np.zeros_like(w)
  db = np.zeros_like(b)
    
  _, C, H, W = x.shape
  _, _, HH, WW = w.shape
    
  for n in range(N):
    for f in range(F):
      for i in range(out_height):
        for j in range(out_width):
          h_start = i * stride
          h_end = h_start + HH
          w_start = j * stride
          w_end = w_start + WW
                    
          dx[n, :, h_start:h_end, w_start:w_end] += dout[n, f, i, j] * w[f]
          dw[f] += dout[n, f, i, j] * xpad[n, :, h_start:h_end, w_start:w_end]
          db[f] += dout[n, f, i, j]
    
  dx = dx[:, :, pad:-pad, pad:-pad] if pad > 0 else dx
    

  # ================================================================ #
  # END YOUR CODE HERE
  # ================================================================ #

  return dx, dw, db


def max_pool_forward_naive(x, pool_param):
  """
  A naive implementation of the forward pass for a max pooling layer.

  Inputs:
  - x: Input data, of shape (N, C, H, W)
  - pool_param: dictionary with the following keys:
    - 'pool_height': The height of each pooling region
    - 'pool_width': The width of each pooling region
    - 'stride': The distance between adjacent pooling regions

  Returns a tuple of:
  - out: Output data
  - cache: (x, pool_param)
  """
  out = None
  
  # ================================================================ #
  # YOUR CODE HERE:
  #   Implement the max pooling forward pass.
  # ================================================================ #
  N, C, H, W = x.shape
  pool_height = pool_param['pool_height']
  pool_width = pool_param['pool_width']    
  stride = pool_param['stride']
    # Compute output spatial dimensions
  H_out = 1 + (H - pool_height) // stride
  W_out = 1 + (W - pool_width) // stride

    # Initialize output tensor    
  out = np.zeros((N, C, H_out, W_out))
    # Perform max pooling
  for n in range(N):  # Iterate over batch
    for c in range(C):  # Iterate over channels
      for i in range(H_out):  # Iterate over output height
        for j in range(W_out):  # Iterate over output width
          h_start = i * stride
          h_end = h_start + pool_height
          w_start = j * stride
          w_end = w_start + pool_width
          
          # Take the maximum value in the pooling region
          out[n, c, i, j] = np.max(x[n, c, h_start:h_end, w_start:w_end])


  # ================================================================ #
  # END YOUR CODE HERE
  # ================================================================ # 
  cache = (x, pool_param)
  return out, cache

def max_pool_backward_naive(dout, cache):
  """
  A naive implementation of the backward pass for a max pooling layer.

  Inputs:
  - dout: Upstream derivatives
  - cache: A tuple of (x, pool_param) as in the forward pass.

  Returns:
  - dx: Gradient with respect to x
  """
  dx = None
  x, pool_param = cache
  pool_height, pool_width, stride = pool_param['pool_height'], pool_param['pool_width'], pool_param['stride']

  # ================================================================ #
  # YOUR CODE HERE:
  #   Implement the max pooling backward pass.
  # ================================================================ #
  N, C, H, W = x.shape
  H_out, W_out = dout.shape[2], dout.shape[3]

  # Initialize dx with zeros (same shape as x)
  dx = np.zeros_like(x)
  
  # Iterate over each dimension to distribute gradients
  for n in range(N):  # Iterate over batch
    for c in range(C):  # Iterate over channels
      for i in range(H_out):  # Iterate over output height
        for j in range(W_out):  # Iterate over output width
          h_start = i * stride
          h_end = h_start + pool_height
          w_start = j * stride                 
          w_end = w_start + pool_width
          
          # Get the pooling region
          x_slice = x[n, c, h_start:h_end, w_start:w_end]

          # Create a mask of the max element
          mask = (x_slice == np.max(x_slice))

          # Backpropagate gradient only to the max element
          dx[n, c, h_start:h_end, w_start:w_end] += mask * dout[n, c, i, j]
  # ================================================================ #
  # END YOUR CODE HERE
  # ================================================================ # 

  return dx

def spatial_batchnorm_forward(x, gamma, beta, bn_param):
  """
  Computes the forward pass for spatial batch normalization.
  
  Inputs:
  - x: Input data of shape (N, C, H, W)
  - gamma: Scale parameter, of shape (C,)
  - beta: Shift parameter, of shape (C,)
  - bn_param: Dictionary with the following keys:
    - mode: 'train' or 'test'; required
    - eps: Constant for numeric stability
    - momentum: Constant for running mean / variance. momentum=0 means that
      old information is discarded completely at every time step, while
      momentum=1 means that new information is never incorporated. The
      default of momentum=0.9 should work well in most situations.
    - running_mean: Array of shape (D,) giving running mean of features
    - running_var Array of shape (D,) giving running variance of features
    
  Returns a tuple of:
  - out: Output data, of shape (N, C, H, W)
  - cache: Values needed for the backward pass
  """
  out, cache = None, None

  # ================================================================ #
  # YOUR CODE HERE:
  #   Implement the spatial batchnorm forward pass.
  #
  #   You may find it useful to use the batchnorm forward pass you 
  #   implemented in HW #4.
  # ================================================================ #
  mode = bn_param['mode']
  eps = bn_param.get('eps', 1e-5)
  momentum = bn_param.get('momentum', 0.9)

  N, C, H, W = x.shape
  x = x.transpose(0,2,3,1).reshape(-1, C) # N*H*W x C

  
  running_mean = bn_param.get('running_mean', np.zeros(C, dtype=x.dtype))
  running_var = bn_param.get('running_var', np.zeros(C, dtype=x.dtype))
  
  if mode == "train":
    sample_mean = np.mean(x, axis=0)
    sample_var = np.var(x, axis=0)

    x_norm = (x-sample_mean)/np.sqrt(sample_var + eps)
    out = gamma * x_norm + beta

    running_mean = momentum * running_var + (1-momentum) * sample_mean
    running_var = momentum * running_var + (1-momentum) * sample_var

    cache = (x, x_norm, sample_mean, sample_var, gamma, beta, eps)
    
  elif mode == "test":
    x_norm = (x- running_mean) / np.sqrt(running_var + eps)
    out = gamma * x_norm + beta
    # ================================================================ #
    # END YOUR CODE HERE
    # ================================================================ #
    
  else:
    raise ValueError('Invalid forward batchnorm mode "%s"' % mode)
  bn_param['running_mean'] = running_mean
  bn_param['running_var'] = running_var
    
  out = out.reshape(N, H, W, C).transpose(0, 3, 1, 2)
  # ================================================================ #
  # END YOUR CODE HERE
  # ================================================================ # 

  return out, cache


def spatial_batchnorm_backward(dout, cache):
  """
  Computes the backward pass for spatial batch normalization.
  
  Inputs:
  - dout: Upstream derivatives, of shape (N, C, H, W)
  - cache: Values from the forward pass
  
  Returns a tuple of:
  - dx: Gradient with respect to inputs, of shape (N, C, H, W)
  - dgamma: Gradient with respect to scale parameter, of shape (C,)
  - dbeta: Gradient with respect to shift parameter, of shape (C,)
  """
  dx, dgamma, dbeta = None, None, None

  # ================================================================ #
  # YOUR CODE HERE:
  #   Implement the spatial batchnorm backward pass.
  #
  #   You may find it useful to use the batchnorm forward pass you 
  #   implemented in HW #4.
  # ================================================================ #
  
  x, x_norm, sample_mean, sample_var, gamma, beta, eps = cache
  N, C, H, W = dout.shape
  dout = dout.transpose(0, 2, 3, 1).reshape(-1, C) # N*H*W x C
  
  dgamma = np.sum(x_norm * dout, axis=0)
  dbeta = np.sum(dout, axis = 0)

  dx_norm = dout * gamma
  dvar = np.sum(dx_norm * (x - sample_mean) * -0.5 * (sample_var + eps)**(-1.5), axis=0)
  dmean = np.sum(dx_norm * -1 / np.sqrt(sample_var + eps), axis = 0) + dvar * np.sum(-2 * np.mean(x- sample_mean), axis=0)

  dx = (dx_norm/np.sqrt(sample_var + eps)) + (2*(x-sample_mean)/(N*H*W)) * dvar + (1/(N*H*W)) * dmean

  dx = dx.reshape(N, H, W, C).transpose(0,3,1,2)
  # ================================================================ #
  # END YOUR CODE HERE
  # ================================================================ # 

  return dx, dgamma, dbeta