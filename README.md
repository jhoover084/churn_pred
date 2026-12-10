Customer Churn Prediction Project

Project

This was my MAT311 final project. We were told to predict if a customer would churn from the data that was given to use. The training data has 303,124 customers and the test data has 133,776. About 30% of customers in the training data churned and 70% stayed. That balance matters: a model that always guessed "stays" would already be about 70% accurate, so I looked at more than just accuracy when comparing models.

Running

Install Python 3 along with the depdencies that is needed for this project. Put both datasets into the src/data/raw. All the code should live in src and feel free to run after that.

Preparing the Data

There were a couple of things we needed to before getting into the training the models. First of all the "support calls" column had the word None along with numbers. I created a column that was called "SupportNone" and kept track of this by using 0 and 1s. The two data columns were stored as text so I made them actual dates by adding the year. Gapdays I turned into the number of days between when a payment was due and when it was paid. Then Payday being the date of the last payment. I droppped a couple of columns including CustomerID, Costumer Status, and Payment Delay because one was just a label and the others were just raw dates. ender, Subscription Type, and Contract Length were one-hot encoded so the models could use them. I then split the data 70/30 keeping it stratified so that the same proportion of churn would be in each. Lastly kept the random seed so these results would be repeatable. 

Baseline Model

This was basically a dummy model based off of one simple rule, if age was over 50 we will predict churn if not we would predict not. It got an accuracy of 78% which is far better than random guessing (estimated at 50%). Its AUC was only 0.67, though. Because the rule only answers yes or no, it can't rank customers from least to most likely to leave, and its ROC curve is just one bend instead of a smooth curve.

KNN

KNN predicts each customer by looking at the k most similar neighbors. Since it works by measuring distance, I scaled all the features to the same range so big numbers like Total Spend wouldn't drown out small ones like Support Calls. I also filled mising values with that columns median, because this specific model can't handle blanks. I tried k = 1, 5, 11, 21, and 51. Accuracy went from 83.3% at k = 1 up to a peak of 85.9% at k = 11, then slowly dropped to 85.4% at k = 51. I picked k = 11. Its AUC was 0.92, a big jump over the baseline. The downsides are that it is slow to make predictions on this many customers and it can't explain its choices.

Decision Tree

The Decision Tree learns from a series of yes or no questions about the featues that sort the customers into groups.  limited it to a depth of 10 so it couldn't memorize the training data. It reached 89.2% accuracy and an AUC of 0.94. Its recall was 94.8%, meaning it caught almost 95% of the customers who actually churned. Its precision was 75.4%, so about one in four customers it flagged ended up staying. The nice thing about this model is it trains in seconds and doesn't need any scaling whatsoever.

The Final Model

After finishing the other models, I wanted to get "creative" like the instructions wanted. So I did some research and look over some of my machine learning 1 notes and found this model HistGradientBoostingClassifier. I learned about this specific model in this article https://www.geeksforgeeks.org/machine-learning/histgradientboostingclassifier-in-sklearn/. Instead of just building one tree, it builds many small trees and the focus is fixing the mistake of the other trees. I thought this was a very interesting option and because the basic decision tree did so well why not give this one a try. I used this specific model with 300 iterations and a learning rate of 0.05. It had the best results on almost every measure: 89.5% accuracy, 96.7% recall, an F1 of 0.847, and an AUC of 0.95. Its accuracy is only slightly above the decision tree's, but it missed far fewer churners (896 vs. 1,416), and its higher AUC means it is better at ranking customers by how likely they are to leave. This ended up being my best kaggle submission and it was pretty awesome to see how well this model did for this specific problem. 

Conclusion 

Each model improved on the one before it. The AUC went from 0.67 for the baseline, to 0.92 for k-NN, to 0.94 for the decision tree, to 0.95 for gradient boosting. The baseline showed that there is pattern in the data, k-NN showed that comparing whole customer profiles captures much more, the decision tree learned clear rules quickly, and gradient boosting combined many trees for the best overall performance. All of the stronger models leaned toward catching churners (high recall) at the cost of some false alarms (lower precision). For a business, that is usually the right trade-off, since reaching out to a customer who wasn't going to leave costs much less than losing one who does.