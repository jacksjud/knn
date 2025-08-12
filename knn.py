import numpy as np
import time

def main():

    #############################################################
    # These first bits are just to help you develop your code
    # and have expected ouputs given. All asserts should pass.
    ############################################################

    # I made up some random 3-dimensional data and some labels for us
    # example_train_x = np.array([ [ 1, 0, 2], [3, -2, 4], [5, -2, 4],
    #                              [ 4, 2, 1.5], [3.2, np.pi, 2], [-5, 0, 1]])
    # example_train_y = np.array([[0], [1], [1], [1], [0], [1]])
  
    # #########
    # # Sanity Check 1: If I query with examples from the training set 
    # # and k=1, each point should be its own nearest neighbor
    
    # for i in range(len(example_train_x)):
    #     assert([i] == get_nearest_neighbors(example_train_x, example_train_x[i], 1))
        
    # #########
    # # Sanity Check 2: See if neighbors are right for some examples (ignoring order)
    # nn_idx = get_nearest_neighbors(example_train_x, np.array( [ 1, 4, 2] ), 2)
    # assert(set(nn_idx).difference(set([4,3]))==set())

    # nn_idx = get_nearest_neighbors(example_train_x, np.array( [ 1, -4, 2] ), 3)
    # assert(set(nn_idx).difference(set([1,0,2]))==set())

    # nn_idx = get_nearest_neighbors(example_train_x, np.array( [ 10, 40, 20] ), 5)
    # assert(set(nn_idx).difference(set([4, 3, 0, 2, 1]))==set())

    # #########
    # # Sanity Check 3: Neighbors for increasing k should be subsets
    # query = np.array( [ 10, 40, 20] )
    # p_nn_idx = get_nearest_neighbors(example_train_x, query, 1)
    # for k in range(2,7):
    #   nn_idx = get_nearest_neighbors(example_train_x, query, k)
    #   assert(set(p_nn_idx).issubset(nn_idx))
    #   p_nn_idx = nn_idx
   
    # #########
    # # Test out our prediction code
    # queries = np.array( [[ 10, 40, 20], [-2, 0, 5], [0,0,0]] )
    # pred = predict(example_train_x, example_train_y, queries, 3)
    # assert( np.all(pred == np.array([[0],[1],[0]])))

    # #########
    # # Test our our accuracy code
    # true_y = np.array([[0],[1],[2],[1],[1],[0]])
    # pred_y = np.array([[5],[1],[0],[0],[1],[0]])                    
    # assert( compute_accuracy(true_y, pred_y) == 3/6)

    # pred_y = np.array([[5],[1],[2],[0],[1],[0]])                    
    # assert( compute_accuracy(true_y, pred_y) == 4/6)



    #######################################
    # Now on to the real data!
    #######################################

    # Load training and test data as numpy matrices 
    train_X, train_y, test_X = load_data()
    

    #######################################
    # Q9 Hyperparmeter Search
    #######################################

    # Search over possible settings of k
    print("Performing 4-fold cross validation")
    for k in [1,3,5,7,9,99,999,8000]:
        t0 = time.time()

        #######################################
        # TODO Compute train accuracy using whole set
        #######################################
        train_pred = predict(train_X, train_y, train_X, k)
        train_acc = compute_accuracy(train_y, train_pred)

        #######################################
        # TODO Compute 4-fold cross validation accuracy
        #######################################
        val_acc, val_acc_var = cross_validation(train_X, train_y , num_folds=4, k=k)
        

        t1 = time.time()
        print("k = {:5d} -- train acc = {:.2f}%  val acc = {:.2f}% ({:.4f})\t\t[exe_time = {:.2f}]".format(k, train_acc*100, val_acc*100, val_acc_var*100, t1-t0))
        
    #######################################


    #######################################
    # Q10 Kaggle Submission
    #######################################


    # TODO set your best k value and then run on the test set
    best_k = 99

    # Make predictions on test set
    pred_test_y = predict(train_X, train_y, test_X, best_k)    
    
    # add index and header then save to file
    test_out = np.concatenate((np.expand_dims(np.array(range(2000),dtype=int), axis=1), pred_test_y), axis=1)
    header = np.array([["id", "income"]])
    test_out = np.concatenate((header, test_out))
    np.savetxt('test_predicted.csv', test_out, fmt='%s', delimiter=',')

######################################################################
# Q7 get_nearest_neighbors 
######################################################################
# Finds and returns the index of the k examples nearest to
# the query point. Here, nearest is defined as having the 
# lowest Euclidean distance. This function does the bulk of the
# computation in kNN. As described in the homework, you'll want
# to use efficient computation to get this done. Check out 
# the documentaiton for np.linalg.norm (with axis=1) and broadcasting
# in numpy. 
#
# Input: 
#   example_set --  a n-by-d matrix of examples where each row
#                   corresponds to a single d-dimensional example
#
#   query --    a 1-by-d vector representing a single example
#
#   k --        the number of neighbors to return
#
# Output:
#   idx_of_nearest --   a k-by- list of indices for the nearest k
#                       neighbors of the query point
######################################################################

def get_nearest_neighbors(example_set, query, k):
    #TODO

    # Find the differences of all training data for new data (query) using broadcasting
    Y = example_set - query

    # Finds the norm across each distance found
    norms = np.linalg.norm(Y, axis=1)

    # Sort norms in ascending order (smallest to largest)
    sorted_norms = np.argsort(norms)

    # Cut off sorted norms by k, since k is 1-index & arrays ar 0-index
    idx_of_nearest = sorted_norms[:k]

    return idx_of_nearest  

def get_weights(distances, e=1e-8):
    return 1/(distances + e)

######################################################################
# Q7 knn_classify_point 
######################################################################
# Runs a kNN classifier on the query point
#
# Input: 
#   examples_X --  a n-by-d matrix of examples where each row
#                   corresponds to a single d-dimensional example
#
#   examples_Y --  a n-by-1 vector of example class labels
#
#   query --    a 1-by-d vector representing a single example
#
#   k --        the number of neighbors to return
#
# Output:
#   predicted_label --   either 0 or 1 corresponding to the predicted
#                        class of the query based on the neighbors
######################################################################

def knn_classify_point(examples_X, examples_y, query, k):
    #TODO
    
    # Get index of closest neighbors for ex. set and current query
    index_of_closest_neighbors = get_nearest_neighbors(examples_X, query, k)

    # Subtract query from all training X points
    Y = examples_X - query

    # Distances - normalized
    raw_distances = np.linalg.norm(Y, axis=1)

    # Indices for raw_distances
    sorted_indices = np.argsort(raw_distances)

    # Sorted distances - ACTUAL normalized distance
    distances = raw_distances[sorted_indices]
    distances_for_weights = distances[index_of_closest_neighbors]

    # Get weights using closest_distances
    weights = get_weights(distances=distances_for_weights)

    # Gets true y for each closest neighbor
    nearest_labels = examples_y[index_of_closest_neighbors].flatten().astype(int)

    # Gets the mode (most frequent label of closest neighbors) - since only option is 0 or 1
        # Multiplying doesn't work bc the weight for the labels is either 1 or 0, so 0s would lose weight
    predicted_labels = np.bincount(nearest_labels, weights=weights)

    # Make 1s be worth more than 0s since data is unbalanced ?
    predicted_labels[-1] *= 1.5

    predicted_label = predicted_labels.argmax()

    return predicted_label




######################################################################
# Q8 cross_validation 
######################################################################
# Runs K-fold cross validation on our training data.
#
# Input: 
#   train_X --  a n-by-d matrix of examples where each row
#                   corresponds to a single d-dimensional example
#
#   train_Y --  a n-by-1 vector of example class labels
#
# Output:
#   avg_val_acc --      the average validation accuracy across the folds
#   var_val_acc --      the variance of validation accuracy across the folds
######################################################################

def cross_validation(train_X, train_y, num_folds=4, k=1):
    #TODO

    # Get a random assortion of the training data
    rand_indices = np.arange(len(train_X))
    np.random.shuffle(rand_indices)

    # Find size of folds
    folds_size = len(train_X) // num_folds

    # Tracker for success
    accuracy = []

        # For each fold 
    for fold in range(num_folds): 
        # Get starting point of fold
        start = fold * folds_size

        # Get ending point of fold
            # Set end to be a folds size away, unless this is the last fold, in which case just set end to be max
        end = start + folds_size if fold != num_folds-1 else len(train_X)

        # Define fake test data range
            # This actually gets the indices of all test data
        results_range = rand_indices[start:end]

        # Define training data range
            # This actually just takes the indices of the remaining data to use as training
        train_range = np.concatenate((rand_indices[:start], rand_indices[end:]))

        # Get training and results data for train_X and train_y

            # This actually gets the values using the indices we just defined for either training or result data
        X_train, X_results = train_X[train_range], train_X[results_range]
        Y_train, Y_results = train_y[train_range], train_y[results_range]

        # Treat each X_results as a query

        predictions = predict(X_train, Y_train , X_results, k)

        # predictions = []
        # for query in X_results:
        #         # Go through every query and get prediction
        #     prediction = knn_classify_point(X_train, Y_train, query, k)
        #         # Save found prediction
        #     predictions.append(prediction)

        # Determine accuracy of current fold
        fold_accuracy = compute_accuracy(Y_results, predictions)

        # Save accuracy
        accuracy.append(fold_accuracy)

    # After all folds
        # Find average accuracy across all folds
    avg_val_acc = np.mean(accuracy)
        # Find variance of accuracy across all folds
    varr_val_acc = np.var(accuracy)

    return avg_val_acc, varr_val_acc



##################################################################
# Instructor Provided Code, Don't need to modify but should read
##################################################################


######################################################################
# compute_accuracy 
######################################################################
# Runs a kNN classifier on the query point
#
# Input: 
#   true_y --  a n-by-1 vector where each value corresponds to 
#              the true label of an example
#
#   predicted_y --  a n-by-1 vector where each value corresponds
#                to the predicted label of an example
#
# Output:
#   predicted_label --   the fraction of predicted labels that match 
#                        the true labels
######################################################################

def compute_accuracy(true_y, predicted_y):
    accuracy = np.mean(true_y == predicted_y)
    return accuracy

######################################################################
# Runs a kNN classifier on every query in a matrix of queries
#
# Input: 
#   examples_X --  a n-by-d matrix of examples where each row
#                   corresponds to a single d-dimensional example
#
#   examples_Y --  a n-by-1 vector of example class labels
#
#   queries_X --    a m-by-d matrix representing a set of queries 
#
#   k --        the number of neighbors to return
#
# Output:
#   predicted_y --   a m-by-1 vector of predicted class labels
######################################################################

def predict(examples_X, examples_y, queries_X, k): 
    # For each query, run a knn classifier
    predicted_y = [knn_classify_point(examples_X, examples_y, query, k) for query in queries_X]

    return np.array(predicted_y,dtype=int)[:,np.newaxis]

# Load data
def load_data():
    # Gets rid of first row and first column (feature names and ids)
    traindata = np.genfromtxt('train.csv', delimiter=',')[1:, 1:]
    
    # Create array of indices - total of 85
    rand_indices = np.arange(85)
    # Create range, which is the indices we want to use (0-4 and 13-19)
    range = np.concatenate((rand_indices[:5],rand_indices[13:20]))

    train_X = traindata[:, :-1]

    # Keep all rows, limit the columns to be of specified range 
    train_X = train_X[:, range]
    train_y = traindata[:, -1]
    train_y = train_y[:,np.newaxis]
    
    test_X = np.genfromtxt('test_pub.csv', delimiter=',')[1:, 1:]
    
    # Keeps rows, limits columns
    test_X = test_X[:, range]



    return train_X, train_y, test_X


    
if __name__ == "__main__":
    main()