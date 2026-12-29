# App Success Prediction

What makes a Google Play app highly rated? A machine learning project on 8,196 apps and 29,692 user reviews (Python, scikit-learn).

## Results in short

- **The best model finds two thirds of the highly rated apps, but about half of its hits are wrong.** It suits screening, not automatic decisions.
- **Install and review counts matter most.** A recent update and the genre also help the prediction.
- **Review texts add information.** On the 816 apps that have reviews, three sentiment features raised ROC-AUC from 0.72 to 0.78 and F1 from 0.55 to 0.61.

Highly rated means a rating of 4.5 or higher. That is 31% of the apps, so F1 for this group is the main measure.

| Model (test set: 1,640 apps) | F1 | ROC-AUC |
|---|---:|---:|
| Baseline: every app highly rated | 0.474 | 0.500 |
| Logistic regression | 0.456 | 0.748 |
| **Logistic regression, tuned** | **0.575** | **0.748** |
| Decision tree, tuned | 0.532 | 0.690 |
| Random forest, tuned | 0.543 | 0.739 |
| Neural network | 0.451 | 0.750 |

Tuning raised F1 but not ROC-AUC. Balanced class weights make the model say "highly rated" more often, but it does not rank the apps better than before.

![Bar charts: install and review counts matter most in both the logistic regression and the random forest](images/permutation-importance.png)

## What I did

1. **Cleaned the data.** Of 10,841 rows, I removed one corrupted row, the apps without a rating and the duplicates. This was done before splitting the data, so no app is in both the training and the test set.
2. **Compared models.** I tuned logistic regression, a decision tree and a random forest with 5-fold cross-validation on the training set and compared them on the test set.
3. **Explained the predictions** with permutation importance and SHAP.
4. **Added the review texts.** I scored the reviews with VADER and tested whether they improve the best model.

## Testing a language model on the reviews

I also tested a small language model (SmolLM2-360M-Instruct) that answered questions with the most relevant reviews as its source. I compared every answer with those reviews:

| Question | What I found |
|---|---|
| What do users complain about in dating apps? | Scams and upload problems were supported. Fake profiles, fees and ads were left out. |
| Are finance apps easy to use for paying bills? | The positive answer ignored complaints about access and navigation. |
| What do users complain about in social apps? | The answer relied on one review and missed complaints about ads and feeds. |
| What do users like about education apps? | The answer added claims about quizzes, games and videos that no review supported. |

My conclusion: a tool like this has to show its sources, be allowed to say "not enough evidence" and have a person who checks the answers.

## Run it yourself

1. Download `googleplaystore.csv` and `googleplaystore_user_reviews.csv` from the [Google Play Store Apps dataset on Kaggle](https://www.kaggle.com/datasets/lava18/google-play-store-apps) and put them in the `data` folder.
2. Install the packages: `pip install -r requirements.txt`
3. Open the notebook: `jupyter notebook app-success-prediction.ipynb`

The whole notebook runs in about a minute on a four-core machine.

## Limits

- The data is from 2018, and install counts are ranges, not exact numbers.
- The results show associations, not causes. Updating an app more often would not necessarily raise its rating.
- The reviews and the ratings come from the same period, so the result does not prove that reviews predict future ratings.
- All models were compared on the same test set, so the best result is slightly optimistic.

## Background

Coursework for Business Analytics II, autumn 2026. The course gave the question, the data and the code for training the neural network and for the language model. That code is not included here.

The notebook is a cleaned-up version of my own code. During the course I used AI to help with code and syntax, suggest preprocessing steps and explain outputs, and I checked the results by running the code. I used Claude Code to prepare the project for publication: it tidied the notebook, added the simple baseline and checked that the results match my original run.

The MIT licence covers the code. The dataset belongs to its author.
