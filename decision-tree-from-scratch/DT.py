import pandas as pd
import math
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import random
import numpy as np 
import pandas as pd
from collections import Counter

full_data = pd.read_csv('Airplane.csv')

if 'id' in full_data.columns:
    full_data = full_data.drop(columns=[full_data.columns[0]])
    full_data.drop(columns=['id'], inplace=True)



full_data['Gender'] = full_data['Gender'].apply(
    lambda x: 1 if x == 'Male'
                else (2 if x == 'Female' 
                else x)
)
if not all(full_data['Customer Type'].isin([1,2])):
    full_data['Customer Type'] = full_data['Customer Type'].apply(
        lambda x: 1 if x == 'Loyal Customer'
                    else (2 if x == 'disloyal Customer' 
                    else x)
    )

if not all(full_data['Age'].isin([10,30,50,70,90])):
    full_data.loc[ full_data['Age'] <= 20 ,             'Age'] = 10 
    full_data.loc[(full_data['Age'] <= 40) & (full_data['Age'] > 20) , 'Age'] = 30 
    full_data.loc[(full_data['Age'] <= 60) & (full_data['Age'] > 40) , 'Age'] = 50 
    full_data.loc[(full_data['Age'] <= 80) & (full_data['Age'] > 60) , 'Age'] = 70 
    full_data.loc[(full_data['Age'] <= 100)& (full_data['Age'] > 80) , 'Age'] = 90

if not all(full_data['Type of Travel'].isin([1,2])):
    full_data['Type of Travel'] = full_data['Type of Travel'].apply(
        lambda x: 1 if x == 'Personal Travel'
                    else (2 if x == 'Business travel' 
                    else x)
    )

if not all(full_data['Class'].isin([1,2,3])):
    full_data['Class'] = full_data['Class'].apply(
        lambda x: 1 if x == 'Eco Plus'
                    else (2 if x == 'Business' 
                    else (3 if x == 'Eco' 
                    else x))
    )

if not all(full_data['Flight Distance'].isin([500,1000,1500,2000,2500,3000,3500,4000,4500,5000])):
    full_data.loc[ full_data['Flight Distance'] <= 500 ,             'Flight Distance'] = 500 
    full_data.loc[(full_data['Flight Distance'] <= 1000)& (full_data['Flight Distance'] > 500) , 'Flight Distance'] = 1000
    full_data.loc[(full_data['Flight Distance'] <= 1500)& (full_data['Flight Distance'] > 1000) , 'Flight Distance'] = 1500 
    full_data.loc[(full_data['Flight Distance'] <= 2000)& (full_data['Flight Distance'] > 1500) , 'Flight Distance'] = 2000
    full_data.loc[(full_data['Flight Distance'] <= 2500)& (full_data['Flight Distance'] > 2000) , 'Flight Distance'] = 2500
    full_data.loc[(full_data['Flight Distance'] <= 3000)& (full_data['Flight Distance'] > 2500) , 'Flight Distance'] = 3000
    full_data.loc[(full_data['Flight Distance'] <= 3500)& (full_data['Flight Distance'] > 3000) , 'Flight Distance'] = 3500
    full_data.loc[(full_data['Flight Distance'] <= 4000)& (full_data['Flight Distance'] > 3500) , 'Flight Distance'] = 4000
    full_data.loc[(full_data['Flight Distance'] <= 4500)& (full_data['Flight Distance'] > 4000) , 'Flight Distance'] = 4500
    full_data.loc[(full_data['Flight Distance'] <= 5000)& (full_data['Flight Distance'] > 4500) , 'Flight Distance'] = 5000



if not all(full_data['Departure Delay in Minutes'].isin([0,15,30,45,60,75,180,480,1080])):
    full_data.loc[ full_data['Departure Delay in Minutes']<=  15 ,              'Departure Delay in Minutes'] = 0 
    full_data.loc[(full_data['Departure Delay in Minutes']<=  30) &  (full_data['Departure Delay in Minutes'] > 15) ,'Departure Delay in Minutes'] = 15
    full_data.loc[(full_data['Departure Delay in Minutes']<=  45) &  (full_data['Departure Delay in Minutes'] > 30) ,'Departure Delay in Minutes'] = 30 
    full_data.loc[(full_data['Departure Delay in Minutes']<= 60) &   (full_data['Departure Delay in Minutes'] > 45) ,'Departure Delay in Minutes'] = 45
    full_data.loc[(full_data['Departure Delay in Minutes']<= 75)&    (full_data['Departure Delay in Minutes'] > 60) ,'Departure Delay in Minutes'] = 60
    full_data.loc[(full_data['Departure Delay in Minutes']<= 120)&   (full_data['Departure Delay in Minutes'] > 75) ,'Departure Delay in Minutes'] = 75
    full_data.loc[(full_data['Departure Delay in Minutes']<=240)&    (full_data['Departure Delay in Minutes'] > 120),'Departure Delay in Minutes'] = 180
    full_data.loc[(full_data['Departure Delay in Minutes']<=720)&    (full_data['Departure Delay in Minutes'] > 240),'Departure Delay in Minutes'] = 480
    full_data.loc[(full_data['Departure Delay in Minutes']<=1600)&   (full_data['Departure Delay in Minutes'] > 720),'Departure Delay in Minutes'] = 1080

if not all(full_data['Arrival Delay in Minutes'].isin([0,15,30,45,60,75,180,480,1080])):
    full_data['Arrival Delay in Minutes'] = full_data['Arrival Delay in Minutes'].fillna(full_data['Arrival Delay in Minutes'].mean())
    full_data.loc[ full_data['Arrival Delay in Minutes']<=  15 ,              'Arrival Delay in Minutes'] = 0 
    full_data.loc[(full_data['Arrival Delay in Minutes']<=  30) &(full_data['Arrival Delay in Minutes'] > 15) , 'Arrival Delay in Minutes'] = 15
    full_data.loc[(full_data['Arrival Delay in Minutes']<=  45) &(full_data['Arrival Delay in Minutes'] > 30) , 'Arrival Delay in Minutes'] = 30 
    full_data.loc[(full_data['Arrival Delay in Minutes']<= 60) & (full_data['Arrival Delay in Minutes'] > 45) ,'Arrival Delay in Minutes'] = 45
    full_data.loc[(full_data['Arrival Delay in Minutes']<= 75) & (full_data['Arrival Delay in Minutes'] > 60) ,'Arrival Delay in Minutes'] = 60
    full_data.loc[(full_data['Arrival Delay in Minutes']<= 120)& (full_data['Arrival Delay in Minutes'] > 75) ,'Arrival Delay in Minutes'] = 75
    full_data.loc[(full_data['Arrival Delay in Minutes']<=240) & (full_data['Arrival Delay in Minutes'] > 120),'Arrival Delay in Minutes'] = 180
    full_data.loc[(full_data['Arrival Delay in Minutes']<=720) & (full_data['Arrival Delay in Minutes'] > 240),'Arrival Delay in Minutes'] = 480
    full_data.loc[(full_data['Arrival Delay in Minutes']<=1600)& (full_data['Arrival Delay in Minutes'] > 720),'Arrival Delay in Minutes'] = 1080


if not all(full_data['satisfaction'].isin([1,2])):
    full_data['satisfaction'] = full_data['satisfaction'].apply(
        lambda x: 1 if x == 'satisfied'
                    else (2 if x == 'neutral or dissatisfied' 
                    else x)
    )
# print(full_data.isnull().sum()) 

full_data.to_csv('Airplane.csv', index=False)

feature_values_dict = {column: full_data[column].unique().tolist() for column in full_data.columns}

temp_data, test_data = train_test_split(full_data, test_size=0.2, random_state=42)
train_data, val_data = train_test_split(full_data, test_size=0.2, random_state=42)

class Node:
    def __init__(self, feature=None, children=None, is_leaf=False, label=None):
        self.feature = feature  
        self.children = children if children is not None else {} 
        self.is_leaf = is_leaf 
        if is_leaf == True:
            self.label = label
        else:
            self.label = None  
 

class DecisionTree:
    def __init__(self):
        self.feature_values_dict = {}
        self.tree = None

    class Node:
        def __init__(self, feature=None, children=None, is_leaf=False, label=None):
            self.feature = feature  
            self.children = children if children is not None else {} 
            self.is_leaf = is_leaf 
            if is_leaf == True:
                self.label = label
            else:
                self.label = None  
 

    
    def gini(self, feature, examples):
        total_samples = len(examples)
        if total_samples == 0:
            return 0
        
        value_counts = examples[feature].value_counts()
        gini_index = 0
        
        for value, count in value_counts.items():
            p_value = count / total_samples  
            count_B = count  
            count_A_and_B = examples[(examples['satisfaction'] == True) & (examples[feature] == value)].shape[0]  
            
            p_condition = count_A_and_B / count_B if count_B > 0 else 0
            gini = 1 - (p_condition ** 2 + (1 - p_condition) ** 2)
            
            gini_index += p_value * gini
        
        return gini_index
    
    def entropy(self, feature, examples):
        total_samples = len(examples)
        if total_samples == 0:
            return 0
        
        value_counts = examples[feature].value_counts()
        entropy = 0 
        
        for value, count in value_counts.items():
            p_value = count / total_samples
            count_B = examples[examples[feature] == value].shape[0]  
            count_A_and_B = examples[(examples['satisfaction'] == True) & (examples[feature] == value)].shape[0]  
            
            p_condition = count_A_and_B / count_B if count_B > 0 else 0
            
            if 0 < p_condition < 1:
                entropy += p_value * (-p_condition * math.log(p_condition, 2) - (1 - p_condition) * math.log(1 - p_condition, 2))
        
        return entropy
    
    def entropy_y(self, examples):
        total_samples = len(examples)
        if total_samples == 0:
            return 0
        p = examples[examples['satisfaction'] == True].shape[0] / total_samples
        if p == 0 or p == 1: 
            return 0
        
        return (-p * math.log(p, 2)) - (1 - p) * math.log((1 - p), 2)
    
    def information_gain(self, examples, feature):
        return self.entropy_y(examples) - self.entropy(feature, examples)
    
    def choose_best_gini(self, examples, features):
        min_gini = float("inf")
        chosen_feature = None 
    
        for feature in features:
            if feature == 'satisfaction': 
                continue
            gini_value = self.gini(feature, examples)  
            if gini_value < min_gini:
                min_gini = gini_value
                chosen_feature = feature  
        return chosen_feature
    
    def choose_best_gain(self, examples, features):
        max_gain = -100
        chosen_feature = None 
    
        for feature in features:
            if feature == 'satisfaction': 
                continue
            gain_value = self.information_gain(examples, feature)  
            if gain_value > max_gain:
                max_gain = gain_value
                chosen_feature = feature  
        return chosen_feature
    
    def choose_best(self, data, features, criterion):
        if criterion == "gini":
            return self.choose_best_gini(data, features)
        elif criterion == "gain":
            return self.choose_best_gain(data, features)
    
    def split_data(self, data, feature):
        a = self.feature_values_dict[feature]
        feature_dict = {}
        for value in a:
            feature_dict[value] = data[data[feature] == value]
        return feature_dict
        
    def DT_hyperparams(self, features, data, min_samples_split, min_samples_leaf, max_depth, criterion, depth=0):
        best_feature = self.choose_best(data, features, criterion)
        
        if best_feature is None or len(features) == 0 or (max_depth is not None and depth >= max_depth):
            label_leaf = "yes" if data['satisfaction'].mean() >= 0.5 else "no"
            return self.Node(is_leaf=True, label=label_leaf)
    
        feature_dict = self.split_data(data, best_feature)
        root = self.Node(feature=best_feature, is_leaf=False)
    
        for value, filtered_data in feature_dict.items():
            if filtered_data.empty or len(filtered_data) < min_samples_split:
                root.children[value] = self.Node(is_leaf=True, label="yes" if data['satisfaction'].mean() >= 0.5 else "no")
            elif (filtered_data['satisfaction'] == 1).all() or (filtered_data['satisfaction'] == 0).all():
                root.children[value] = self.Node(is_leaf=True, label="yes" if (filtered_data['satisfaction'] == 1).all() else "no")
            elif len(filtered_data) < min_samples_leaf:
                root.children[value] = self.Node(is_leaf=True, label="yes" if data['satisfaction'].mean() >= 0.5 else "no")
            else:
                remaining_features = features.copy()
                remaining_features.remove(best_feature)
                root.children[value] = self.DT_hyperparams(remaining_features, filtered_data, min_samples_split, min_samples_leaf, max_depth, criterion, depth+1)
    
        return root
    
    def predict_sample(self, node, sample):
        if node.is_leaf:
            return 1 if node.label == "yes" else 0
        return self.predict_sample(node.children.get(sample[node.feature], node), sample)
   
    def accuracy(self, tree, data):
        predictions = []
        for _, row in data.iterrows():
            predictions.append(self.predict_sample(tree, row))
        correct = (predictions == data['satisfaction']).sum() 
        return correct / len(data)  
    
    def train(self, train_data):
        self.feature_values_dict = feature_values_dict
        features = list(train_data.columns.drop('satisfaction'))
        self.tree = self.DT_hyperparams(features, train_data, min_samples_split=15, min_samples_leaf=1, max_depth=3, criterion="gini", depth=0)
        return self.tree

    
    def validate(self, val_data):
        return self.accuracy(self.tree, val_data)
    
    def test(self, test_data):
        return self.accuracy(self.tree, test_data)
    
    def print_tree(self, node, data, prefix="", is_last=True):
        connector = "└── " if is_last else "├── "

        if node.is_leaf:
            print(prefix + connector + f"[ {node.label} ]")
        else:
            gini_value = self.gini(node.feature, data)
            gain_value = self.information_gain(data, node.feature)
            print(prefix + connector + f"{node.feature}  (Gini: {gini_value:.3f}, Gain: {gain_value:.3f})")

        new_prefix = prefix + ("    " if is_last else "│   ")

        num_children = len(node.children)
        for i, (value, child) in enumerate(node.children.items()):
            is_last_child = (i == num_children - 1)
            filtered_data = data[data[node.feature] == value]
            print(new_prefix + f"├── {node.feature} = {value}")
            self.print_tree(child, filtered_data, new_prefix, is_last_child)
  

dt = DecisionTree()
dt.train(train_data)
print(f"Train Accuracy: {dt.accuracy(dt.tree, train_data):.2%}")
print(f"Validation Accuracy: {dt.validate(val_data):.2%}")
print(f"Test Accuracy: {dt.test(test_data):.2%}")

root_node = dt.DT_hyperparams(train_data.columns.tolist(), train_data, min_samples_split=15, min_samples_leaf=1, max_depth=6, criterion="gini", depth=0)  
dt.print_tree(root_node, train_data)  

