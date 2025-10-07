<a name="readme-top"></a>

# Introduction to predictive analysis

We will use the same Titanic dataset that we used in Assignment 5. However, now we will split the file into two parts:

The following is the training dataset: Titanic_crew_train.csv

Download Titanic_crew_train.csv

The following is the testing dataset with the answers: Titanic_crew_test.csv

Download Titanic_crew_test.csv

 

Normally, you would not know what the correct answers are in your test file. However, since this is not real life you will be able to improve your functions to see if you can improve them.
The gist of the assignment

You will be using different algorithms to predict the survival of each individual and the age that they were at the time of the Titanic capsizing in the test dataset.

For each algorithm, the idea is to use your knowledge of the dataset from Assignment 4 to apply it to the different algorithms for prediction.

There are 226 people listed in the test dataset. Your task is to predict the answer (survived or age) with algorithms that you will use based on the training dataset. You will then report back on how successful each of your algorithms was for the test dataset. You will be able to do this because the test dataset actually gives you the answer as to if the person survived or not and what their age was.

For example, referring only to the survived prediction, the first person in the test set (O'LOUGHLIN, Dr William Francis Norman) did not survive. If your algorithm predicted that he would survive then you would get that one wrong. The third person (THOMPSON, Mr John William) survived. If your algorithm predicted that he would survive then you get that one right.

Note, that although there are 226 crew members listed, only 178 of them are known if they survived or not. Therefore, you can only use those 178 crew for predicting survival.

As for predicting their age, all 226 have their ages listed.

So, for survival, if your first algorithm got 160 right and 20 wrong then you would report something like this (you can include a percentage as well, but please tell me how many you got right out of 178):

Survived prediction: Neural Networks: 160/178.

 
Survived Prediction

You will use the following algorithms to predict who survived and who died:

    Decision tree
    Neural networks

 
Age Prediction

 You will use the following algorithms to predict the age (how much people paid):

    Linear regression
    Decision tree
    Neural networks

Please report your MSE (Mean Squared Error) for each of the algorithms.

 
How to report

Please make it easy to differentiate between the two predictions and make it easy to see which algorithm did how well.

For example:

Survived prediction:
Decision trees: <correct>/178
Neural networks: <correct>/178

*Note 1: printing out your confusion matrix and classification report would be very helpful too!

Age prediction:
Linear regression: MSE: 
Decision trees: MSE:
Neural networks: MSE:

*Note 2: don't bother with a confusion matrix for the age prediction.

 
NOTES

Note 1: You can presume that I will have both files in the directory where I run your code.

Note 2:

Please do as much preprocessing (e.g. data wrangling) as you can before turning it in. You may submit multiple files (e.g. files that contain information for your neural networks) in a zip file.

If you do preprocessing in determining the best features (e.g. RFE, SelectKBest, etc.) - there is no need to do it what you turn in. Anything that does not have to be done at runtime can be done before turning in your assignment.

Note 3: The files may not be as clean as you need them to be, so you will likely need to clean them.
Some Rubric (3)		
Some Rubric (3)
Criteria	Ratings	Pts
Each result of running the two algorithms is presented in a <number correct>/<number of people in test dataset - 178>
	
8 pts
Full Marks
0 pts
No Marks
	
/ 8 pts
Linear Regression is used for age prediction (I can find it in the code!) and MSE is reported.
	
17 pts
Full Marks
0 pts
No Marks
	
/ 17 pts
Neural networks are used for survival and age prediction (I can find it in the code!)and MSE is reported for age prediction.
	
30 pts
Full Marks
0 pts
No Marks
	
/ 30 pts
Decision trees are used for survival and age prediction (I can find it in the code!) and MSE is reported for age prediction.
	
30 pts
Full Marks
0 pts
No Marks
	
/ 30 pts
Linear Regression's results are reasonable.
	
5 pts
Full Marks
0 pts
No Marks
	
/ 5 pts
Neural Network's results are reasonable.
	
5 pts
Full Marks
0 pts
No Marks
	
/ 5 pts
Decision tree's results are reasonable.
	
5 pts
Full Marks
0 pts
No Marks
	
/ 5 pts
Total Points: 0

Choose a submission type
Drag a file here, or click to select a file to uploadDrag a file here, orChoose a file to uploadFile permitted: PY
or
 


--------------------------------------------------------------------------------------------------------------------------
== We're Using GitHub Under Protest ==

This project is currently hosted on GitHub.  This is not ideal; GitHub is a
proprietary, trade-secret system that is not Free and Open Souce Software
(FOSS).  We are deeply concerned about using a proprietary system like GitHub
to develop our FOSS project. I have a [website](https://bellKevin.me) where the
project contributors are actively discussing how we can move away from GitHub
in the long term.  We urge you to read about the [Give up GitHub](https://GiveUpGitHub.org) campaign 
from [the Software Freedom Conservancy](https://sfconservancy.org) to understand some of the reasons why GitHub is not 
a good place to host FOSS projects.

If you are a contributor who personally has already quit using GitHub, please
email me at **bellKevin@pm.me** for how to send us contributions without
using GitHub directly.

Any use of this project's code by GitHub Copilot, past or present, is done
without our permission.  We do not consent to GitHub's use of this project's
code in Copilot.

![Logo of the GiveUpGitHub campaign](https://sfconservancy.org/img/GiveUpGitHub.png)

<p align="right"><a href="#readme-top">back to top</a></p>
