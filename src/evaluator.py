#from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score


#class ModelEvaluator:
#    """Класс для оценки обученной модели классификации."""

 #   def __init__(self, model, X_test, y_test):
 #       self.model = model
 #       self.X_test = X_test
  #      self.y_test = y_test
        self.metrics = {}

   # def evaluate(self):
    #    y_pred = self.model.predict(self.X_test)
     #   y_proba = self.model.predict_proba(self.X_test)[:, 1]

      #  self.metrics = {
       #     "Accuracy": round(accuracy_score(self.y_test, y_pred), 3),
        #    "ROC-AUC": round(roc_auc_score(self.y_test, y_proba), 3),
         #   "Precision": round(precision_score(self.y_test, y_pred), 3),
          #  "Recall": round(recall_score(self.y_test, y_pred), 3),
           # "F1-score": round(f1_score(self.y_test, y_pred), 3),
     #   }
      #  return self.metrics

   # def print_report(self):
    #    print("Оценка модели:")
     #   for name, value in self.metrics.items():
      #      print(f"  {name}: {value}")


#if __name__ == "__main__":
 #   import joblib
  #  from sklearn.model_selection import train_test_split
   # from preprocessing import load_data, prepare_data

 #   df = prepare_data(load_data())
  #  X = df.drop(columns=["target"])
#    y = df["target"]

 #   _, X_test, _, y_test = train_test_split(
  #      X, y, test_size=0.2, stratify=y, random_state=42
   # )

    #scaler = joblib.load("models/scaler.pkl")
    #X_test_scaled = scaler.transform(X_test)

    #model = joblib.load("models/random_forest.pkl")
    #evaluator = ModelEvaluator(model, X_test_scaled, y_test)
    #evaluator.evaluate()
    #evaluator.print_report()