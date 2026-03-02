import numpy as np

class Softmax(object):

  def __init__(self, dims=[10, 3073]):
    self.init_weights(dims=dims)

  def init_weights(self, dims):
    """
    Initializes the weight matrix of the Softmax classifier.  
    Note that it has shape (C, D) where C is the number of 
    classes and D is the feature size.
    """
    self.W = np.random.normal(size=dims) * 0.0001

  def loss(self, X, y):
    """
    Calculates the softmax loss.
  
    Inputs have dimension D, there are C classes, and we operate on minibatches
    of N examples.
  
    Inputs:
    - X: A numpy array of shape (N, D) containing a minibatch of data.
    - y: A numpy array of shape (N,) containing training labels; y[i] = c means
      that X[i] has label c, where 0 <= c < C.
  
    Returns a tuple of:
    - loss as single float
    """
    
    loss = 0.0

    scores = X @ self.W.T

    max_scores = np.max(scores, axis=1, keepdims=True)
    scores -= max_scores

    exp_scores = np.exp(scores)  # Exponentiate the scores
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)  # Normalize

    for i in range(X.shape[0]):
      loss += -np.log(probs[i][y[i]])


    # Average the loss over all examples
    loss /= X.shape[0]
    
    # ================================================================ #
    # END YOUR CODE HERE
    # ================================================================ #

    return loss

  def loss_and_grad(self, X, y):
    """
    Same as self.loss(X, y), except that it also returns the gradient.

    Output: grad -- a matrix of the same dimensions as W containing 
      the gradient of the loss with respect to W.
    """

    loss = 0.0
    grad = np.zeros_like(self.W)
    C = self.W.shape[0]
    # ================================================================ #
    # YOUR CODE HERE:
    #   Calculate the softmax loss and the gradient. Store the gradient
    #   as the variable grad.
    # ================================================================ #
    N = X.shape[0]
    # (N, C) matrix

    for i in range(N):  # Loop through each data point
        scores = X[i] @ self.W.T  # Shape (C,)

        scores -= np.max(scores)  # Subtract the max score for stability

        exp_scores = np.exp(scores)  # Exponentiate the scores
        probs = exp_scores / np.sum(exp_scores)  # Normalize to get probabilities

        loss += -np.log(probs[y[i]])  # Add the negative log probability of the correct class

        for c in range(C):  # Loop through each class
            if c == y[i]:  # For the correct class
                grad[c, :] += (probs[c] - 1) * X[i]
            else:  # For other classes
                grad[c, :] += probs[c] * X[i]

    # Step 6: Average the loss and gradient over the batch
    loss /= N
    grad /= N
    # ================================================================ #
    # END YOUR CODE HERE
    # ================================================================ #

    return loss, grad

  def grad_check_sparse(self, X, y, your_grad, num_checks=10, h=1e-5):
    """
    sample a few random elements and only return numerical
    in these dimensions.
    """
  
    for i in np.arange(num_checks):
      ix = tuple([np.random.randint(m) for m in self.W.shape])
  
      oldval = self.W[ix]
      self.W[ix] = oldval + h # increment by h
      fxph = self.loss(X, y)
      self.W[ix] = oldval - h # decrement by h
      fxmh = self.loss(X,y) # evaluate f(x - h)
      self.W[ix] = oldval # reset
  
      grad_numerical = (fxph - fxmh) / (2 * h)
      grad_analytic = your_grad[ix]
      rel_error = abs(grad_numerical - grad_analytic) / (abs(grad_numerical) + abs(grad_analytic))
      print('numerical: %f analytic: %f, relative error: %e' % (grad_numerical, grad_analytic, rel_error))

  def fast_loss_and_grad(self, X, y):
    """
    A vectorized implementation of loss_and_grad. It shares the same
    inputs and ouptuts as loss_and_grad.
    """
    loss = 0.0
    grad = np.zeros_like(self.W)
    C = self.W.shape[0]
  
    scores = X @ self.W.T

    max_scores = np.max(scores, axis=1, keepdims=True)
    scores -= max_scores

    exp_scores = np.exp(scores)  # Exponentiate the scores
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)  # Normalize

    for i in range(X.shape[0]):
      loss += -np.log(probs[i][y[i]])


    # Average the loss over all examples
    loss /= X.shape[0]
    
    # Gradient with respect to W

    probs[np.arange(X.shape[0]), y] -= 1 
    grad = ((X.T @ probs) / X.shape[0]).T
    # ================================================================ #
    # END YOUR CODE HERE
    # ================================================================ #

    return loss, grad

  def train(self, X, y, learning_rate=1e-3, num_iters=100,
            batch_size=200, verbose=False):
    """
    Train this linear classifier using stochastic gradient descent.

    Inputs:
    - X: A numpy array of shape (N, D) containing training data; there are N
      training samples each of dimension D.
    - y: A numpy array of shape (N,) containing training labels; y[i] = c
      means that X[i] has label 0 <= c < C for C classes.
    - learning_rate: (float) learning rate for optimization.
    - num_iters: (integer) number of steps to take when optimizing
    - batch_size: (integer) number of training examples to use at each step.
    - verbose: (boolean) If true, print progress during optimization.

    Outputs:
    A list containing the value of the loss function at each training iteration.
    """
    num_train, dim = X.shape
    num_classes = np.max(y) + 1 # assume y takes values 0...K-1 where K is number of classes

    self.init_weights(dims=[np.max(y) + 1, X.shape[1]])	# initializes the weights of self.W

    # Run stochastic gradient descent to optimize W
    loss_history = []

    for it in np.arange(num_iters):
      X_batch = None
      y_batch = None

      # ================================================================ #
      # YOUR CODE HERE:
      #   Sample batch_size elements from the training data for use in 
      #     gradient descent.  After sampling,
      #     - X_batch should have shape: (batch_size, dim)
      #     - y_batch should have shape: (batch_size,)
      #   The indices should be randomly generated to reduce correlations
      #   in the dataset.  Use np.random.choice.  It's okay to sample with
      #   replacement.
      # ================================================================ #
      batch_indices = np.random.choice(num_train, batch_size, replace=True)  # Random samples of indices
      X_batch = X[batch_indices]  # Select the corresponding data
      y_batch = y[batch_indices]  # Select the corresponding labels
      # ================================================================ #
      # END YOUR CODE HERE
      # ================================================================ #

      # Evaluate loss and gradient
      loss, grad = self.fast_loss_and_grad(X_batch, y_batch)
      loss_history.append(loss)

    
      # ================================================================ #
      # YOUR CODE HERE:
      # Update the parameters, self.W, with a gradient step
      # ================================================================ #
      self.W -= learning_rate * grad  # Perform gradient descent step
      # ================================================================ #
      # ================================================================ #
      # END YOUR CODE HERE
      # ================================================================ #

      if verbose and it % 100 == 0:
        print('iteration {} / {}: loss {}'.format(it, num_iters, loss))

    return loss_history

  def predict(self, X):
    """
    Inputs:
    - X: N x D array of training data. Each row is a D-dimensional point.

    Returns:
    - y_pred: Predicted labels for the data in X. y_pred is a 1-dimensional
      array of length N, and each element is an integer giving the predicted
      class.
    """
    y_pred = np.zeros(X.shape[1])
    # ================================================================ #
    # YOUR CODE HERE:
    #   Predict the labels given the training data.
    # ================================================================ #
    N = X.shape[0]

    # Compute the scores for each class (shape: N x C)
    scores = X @ self.W.T  

    # Predicted labels: indices of the max scores for each example
    y_pred = np.argmax(scores, axis=1)  # For each row (data point), get the index of the max value

    return y_pred
    # ================================================================ #
    # END YOUR CODE HERE
    # ================================================================ #


