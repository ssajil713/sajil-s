import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
df= pd.read_csv("winequality-red.csv")
x = df[["fixed acidity", "volatile acidity", "citric acid", "residual sugar",
        "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
        "pH", "sulphates", "alcohol"]]
y = df["quality"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
model = Sequential()
Dense(10, activation="relu", input_shape=(11,)),
Dense(10, activation="relu"),
Dense(10, activation="relu"),
Dense(1)
model.compile(optimizer='adam', loss='mse')
model.fit(x_train, y_train, epochs=100, verbose=1)
model.save('wine_model.keras')
loss = model.evaluate(x_test, y_test)
