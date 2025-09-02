#importing the dependencies.

import numpy as np 
import pandas as pd
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import streamlit as st

#load the dataset
credit_card_data=pd.read_csv('creditcard.csv')


#seperating and cleaning the data
legit =credit_card_data[credit_card_data.Class==0] 
fraud =credit_card_data[credit_card_data.Class==1]


legit_sample=legit.sample(n=294) 

new_dataset=pd.concat([legit_sample,fraud],axis=0) 


X=new_dataset.drop(columns='Class',axis=1) 
Y=new_dataset['Class']

#spliting the data
X_train,X_test, Y_train, Y_test =train_test_split(X,Y,test_size=0.2,stratify=Y, random_state=2) 

model=LogisticRegression(solver='liblinear')

#training the model
model.fit(X_train,Y_train)


X_train_prediction=model.predict(X_train) 
training_data_accuracy=accuracy_score(X_train_prediction,Y_train)



X_test_prediction = model.predict(X_test)
test_data_accuracy=accuracy_score(X_test_prediction,Y_test)

#checking the accuracy

print("Accuracy on training data",training_data_accuracy)
print("Accuracy on test data",test_data_accuracy)

print(X_test_prediction)

# web app
st.title("credit card fraud detection model")

input_df=st.text_input('Enter all required feature values')

input_df_splited=input_df.split(',')

submit=st.button("submit")

if submit:
    features= np.asarray(input_df_splited,dtype=np.float64)
    prediction =model.predict(features.reshape(1,-1))
    
    if prediction[0]==0:
        st.write("legitimate")
    else:
        st.write("fraud")
        
st.subheader("Training Data Accuracy ")
st.write(training_data_accuracy)

st.subheader("Test Data Accuracy")
st.write(test_data_accuracy)