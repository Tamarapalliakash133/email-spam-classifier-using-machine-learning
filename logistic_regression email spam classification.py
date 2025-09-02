import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score,confusion_matrix
import streamlit as st

a = pd.read_csv("email_dataset.csv",encoding='latin1')

b = a.drop(["Unnamed: 2","Unnamed: 3","Unnamed: 4"],axis = 1)

x = b["v2"]
y = b["v1"]

main = LabelEncoder()
y = main.fit_transform(y)



x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.30,random_state = 42)

las = TfidfVectorizer(stop_words = "english",max_features = 3000)
x_train = las.fit_transform(x_train)
x_test = las.transform(x_test)

main1 = LogisticRegression()
main1.fit(x_train,y_train)

st.title("Email Spam Detection")

with st.form(key='my_form'):
    mail = st.text_input("Enter the mail")
    submit = st.form_submit_button("Predict")

if submit:
    a = las.transform([mail])
    b = main1.predict(a)
    p_l = main.inverse_transform(b)
    st.write("The mail is  ",p_l[0])
























