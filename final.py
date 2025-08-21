import os
import json
import gzip
import copy
import pickle

import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib import pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.preprocessing import OneHotEncoder

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SparseDataset(torch.utils.data.Dataset):
    """
    Custom Dataset for sparse data.
    Args:
        X (sparse matrix): Feature matrix.
        y (array-like): Target variable.
    Outputs:
        __getitem__(idx): Returns a tuple (X[idx], y[idx]) where X[idx] is the feature vector and y[idx] is the target value.

    """
    def __init__(self, X, y):
        self.X = X
        self.y = y.astype(np.float32).reshape(-1, 1)  # Reshape to (N, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].squeeze().astype(np.float32)
        y = self.y[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def torch_predict(model, dataset, batch_size=1000, collate_fn=None):
        """
        Predict using the trained model on the dataset.
        Args:
            model (torch.nn.Module): Trained PyTorch model.
            dataset (SparseDataset): Dataset to predict on.
            batch_size (int): Batch size for DataLoader.
            collate_fn (callable, optional): Custom collate function for DataLoader.
        Returns:
            np.ndarray: Predictions for the dataset.
        """
        model.eval()
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        preds = []
        with torch.no_grad():
            for X, _ in loader:  # Note: y is dummy, we only care about X
                X = X.to(device)
                pred = model(X).cpu().numpy().squeeze()
                preds.append(pred)

        return np.concatenate(preds)

def find_avg_authors(authors_avg_comments, author):
    """
    Find the average number of comments for a given author.
    Args:
        authors_avg_comments (dict): Dictionary mapping authors to their average comments.
        author (str or list): Author name or list of author names.
    Returns:
        float: Average number of comments for the author(s).
    """
    count = 0
    #print("author", author)
    if author is None or isinstance(author, float) and pd.isna(author):
        return 0
    #print("author", author)
    for auth in author: 
        #print("auth", auth)
        if pd.isna(auth):
            continue
        for a in authors_avg_comments:
            #print("a", a)
            if auth == a:
                #print("found ", authors_avg_comments[a])
                count += authors_avg_comments[a]
    return count / len(author) if len(author) > 0 else 0

def find_avg_topics(topics_list, topics):
    """
    Find the average number of comments for a given topic.
    Args:
        topics_list (dict): Dictionary mapping topics to their average comments.
        topics (list): List of topic names.
    Returns:
        float: Average number of comments for the topic(s).
    """
    topic_string = ''
    for topic in topics:
        topic_string += topic + ', '
    topic_string = topic_string[:-2] 
    #print("topics_list", topic_string)
    for t in topics_list:
        #print("t", t)
        if t == topic_string:
           # print("found", t)
            #print("comments", topics_list[t])
            #print("topics_list", topics_list)
            #print("topics_list[t]", topics_list[t])
            
            return topics_list[t]
    return 0
    #raise ValueError(f"Topics not found for URL: {entry['url']}")

def extract(data, authors_avg_comments, topics_list):
    """
    Extracts and processes data from a list of dictionaries.
    Args:
        data (list): List of dictionaries containing the data.
        authors_avg_comments (dict): Dictionary mapping authors to their average comments.
        topics_list (dict): Dictionary mapping topics to their average comments.
    Returns:
        tuple: A tuple containing processed contents, topics, authors, dates, topic embeddings, average authors, and average topics.
    """

    contents = []
    topics = []
    authors = []
    dates = []
    topics_embeddings = []
    avg_topics = []
    avg_authors = []

    for d in data:
        title = d.get('title', '')
        lead = d.get('lead', '')
        topics_d = d.get('topics', [])
        if isinstance(topics_d, list):
            joind_topics =  ", ".join(str(topic) for topic in topics_d if topic)
        else:
            # In case topics is not a list, we use the single topic or 'unknown'
            joind_topics = str(d.get('topics', 'unknown'))
        topics.append(joind_topics)
        paragraphs = "\n\n".join(d['paragraphs']) if isinstance(d.get('paragraphs'), list) else d.get('paragraphs', '')

        # Join authors if list, and handle non-string values
        if isinstance(d.get('authors'), list):
        # Convert non-string items in the authors list to strings
            joined_authors = ", ".join(str(author) for author in d['authors'] if author)
        else:
            # In case authors is not a list, we use the single author or 'unknown'
            joined_authors = str(d.get('authors', 'unknown'))
        # Concatenate title, lead, and paragraphs into one string
        #make 3 titles combined
        title = title + " " + title + " " + title
        lead = lead + " " + lead 
        full_text = f"{title}\n{lead}\n{paragraphs}"

        contents.append(full_text)
        topics_embeddings.append(d.get('topic_embeddings'))
        authors.append(joined_authors)
        dates.append(d.get('date'))
        #check if author is pd.isna
       
        avg_authors.append(find_avg_authors(authors_avg_comments, d.get('authors')))
        
        avg_topics.append(find_avg_topics(topics_list, d.get('topics')))



    return contents, topics, authors, dates, topics_embeddings, avg_authors, avg_topics
    #return contents, topics_embeddings, authors, dates  

"""
MODELS
"""
class SimpleAttention(nn.Module):
    def __init__(self, input_dim):
        super(SimpleAttention, self).__init__()
        self.attention = nn.Linear(input_dim, 1)

    def forward(self, x):
        # x: (batch_size, input_dim)
        attn_weights = torch.softmax(self.attention(x), dim=1)  # (batch_size, 1)
        attended = x * attn_weights  # (batch_size, input_dim)
        return attended

class EvenBetterWithAttention(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        # Attention module
        self.attention = SimpleAttention(input_dim)

        # Stages with residual connections and dropout after each stage
        self.stage1 = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.stage2 = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.stage3 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        self.stage4 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # Optional linear to match skip connection dims if needed
        self.proj = nn.Linear(256, 128)  # Only if needed

        # Learnable attention weights across stages
        self.attn_stage1 = nn.Linear(512, 1)
        self.attn_stage2 = nn.Linear(256, 1)
        self.attn_stage3 = nn.Linear(128, 1)

    def forward(self, x):
        # Apply attention to input
        x = self.attention(x)

        # Stage 1
        out1 = self.stage1(x)
        attn_weights1 = torch.softmax(self.attn_stage1(out1), dim=1)
        out1 = out1 * attn_weights1

        # Stage 2
        out2 = self.stage2(out1)
        attn_weights2 = torch.softmax(self.attn_stage2(out2), dim=1)
        out2 = out2 * attn_weights2

        # Stage 3
        out3 = self.stage3(out2)
        attn_weights3 = torch.softmax(self.attn_stage3(out3), dim=1)
        out3 = out3 * attn_weights3

        # Residual connections and final stage
        skip = self.stage2(out1)
        if out3.shape[1] != skip.shape[1]:
            skip = self.proj(skip)

        out3 += skip
        out = self.stage4(out3)
        return out

def authors_avg_comments_extract(train_embeddings_list):
    """
    Extracts average number of comments for each author from the training data.
    Args:
        train_embeddings_list (list): List of dictionaries containing training data.
    Returns:
        dict: Dictionary mapping authors to their average number of comments.
    """
    comments_num = 0
    comment_range = 0
    authors_list = []
    authors_avg_comments = {}


    for i in range(len(train_embeddings_list)):
        for auth in train_embeddings_list[i]['authors']:
            if pd.isna(auth):
                continue
            if auth not in authors_list:
                authors_list.append(auth)
    for i in range(len(train_embeddings_list)):
        for auth in train_embeddings_list[i]['authors']:
            if pd.isna(auth):
                continue
            if auth not in authors_list:
                authors_list.append(auth)
            

    for authors in authors_list:
        comments_num = 0
        author_found = False
        comment_range = 0

        for entry in train_embeddings_list:
            if authors in entry['authors']:
                comments_num += entry['n_comments']
                comment_range += 1
                author_found = True
        if author_found:
            authors_avg_comments[authors] = comments_num / comment_range if comment_range > 0 else 0
        else:
            raise ValueError(f"Authors not found for URL: {entry['url']}")
    return authors_avg_comments


def topics_avg_comments_extract(train_embeddings_list):
    """
    Extracts average number of comments for each topic from the training data.
    Args:
        train_embeddings_list (list): List of dictionaries containing training data.
    Returns:
        dict: Dictionary mapping topics to their average number of comments.
    """
    topics_list = []
    for i in range(len(train_embeddings_list)):
        topic_string = ''
        for topic in train_embeddings_list[i]['topics']:
            topic_string += topic + ', '
        do_add = True
        topic_string = topic_string[:-2]  # Remove the last comma and space
        for topic in topics_list:
            if topic == topic_string:
                do_add = False
                break
        if do_add:
            topics_list.append(topic_string)

    topics_comments = {}
    for topic in topics_list:
        comments_num = 0
        comment_range = 0
        for entry in train_embeddings_list:
            topic_str = ''
            for t in entry['topics']:
                topic_str += t + ', '
            topic_str = topic_str[:-2]
            if topic_str == topic:
                comments_num += entry['n_comments']
                comment_range += 1
        
        topics_comments[topic] = comments_num / comment_range if comment_range > 0 else 0
    return topics_comments

def dense_to_dataset(X, y):
    """
    Converts dense data to a PyTorch dataset.
    Args:
        X (array-like): Feature matrix.
        y (array-like): Target variable.
    Returns:
        SparseDataset: PyTorch dataset containing the dense data.
    """
    return SparseDataset(X, y)

"""
MODELS
"""
class Linear(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.model = nn.Linear(inputs, 1)

    def forward(self, x):
        return self.model(x)


class SimpleAttention(nn.Module):
    def __init__(self, input_dim):
        super(SimpleAttention, self).__init__()
        self.attention = nn.Linear(input_dim, 1)

    def forward(self, x):
        # x: (batch_size, input_dim)
        attn_weights = torch.softmax(self.attention(x), dim=1)  # (batch_size, 1)
        attended = x * attn_weights  # (batch_size, input_dim)
        return attended

class MyModel(nn.Module):
    def __init__(self, input_dim):
        super(MyModel, self).__init__()
        self.attention = SimpleAttention(input_dim)
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.attention(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class DeepRegressor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.model(x)
    
class BetterRegressor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.model(x)
    

class WideRegressor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.stage2 = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.stage3 = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        self.stage4 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.stage5 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # Optional linear to match skip connection dims if needed
        self.proj = nn.Linear(512, 256)

    def forward(self, x):
        out = self.stage1(x)
        skip = self.stage2(out)
        out = self.stage3(skip)


        # If output dims don't match, project
        if out.shape[1] != skip.shape[1]:
            skip = self.proj(skip)

        out += skip  # Residual connection
        out = self.stage4(out)
        out = self.stage5(out)
        return out
    
class EvenBetterRegressor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.stage2 = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.stage3 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        self.stage4 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # Optional linear to match skip connection dims if needed
        self.proj = nn.Linear(256, 128)  # Only if needed

    def forward(self, x):
        out = self.stage1(x)
        skip = self.stage2(out)
        out = self.stage3(skip)

        # If output dims don't match, project
        if out.shape[1] != skip.shape[1]:
            skip = self.proj(skip)

        out += skip  # Residual connection
        out = self.stage4(out)
        return out


class EvenEvenBetterRegressor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, 512)

        self.stage1 = nn.Sequential(
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256)
        )

        self.stage2 = nn.Sequential(
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128)
        )

        self.stage3 = nn.Sequential(
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64)
        )

        self.output_head = nn.Sequential(
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 1)
        )

        # Projection layers for residuals if needed
        self.proj1 = nn.Linear(512, 256)
        self.proj2 = nn.Linear(256, 128)
        self.proj3 = nn.Linear(128, 64)

        self._initialize_weights()

    def forward(self, x):
        x = self.input_proj(x)

        out1 = self.stage1(x)
        skip1 = self.proj1(x)  # residual from input
        out1 = out1 + skip1

        out2 = self.stage2(out1)
        skip2 = self.proj2(out1)
        out2 = out2 + skip2

        out3 = self.stage3(out2)
        skip3 = self.proj3(out2)
        out3 = out3 + skip3

        return self.output_head(out3)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)



class DualBranchRegressor(nn.Module):
    def __init__(self, text_dim, context_dim):
        super().__init__()
        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.context_branch = nn.Sequential(
            nn.Linear(context_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        combined_input_dim = 512 + 128

        self.stage1 = nn.Sequential(
            nn.Linear(combined_input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.stage2 = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.stage3 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        self.stage4 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        self.proj = nn.Linear(256, 128)

    def forward(self, text_input, context_input):
        text_out = self.text_branch(text_input)
        context_out = self.context_branch(context_input)

        x = torch.cat((text_out, context_out), dim=1)

        out = self.stage1(x)
        skip = self.stage2(out)
        out = self.stage3(skip)

        if out.shape[1] != skip.shape[1]:
            skip = self.proj(skip)

        out = out + skip
        out = self.stage4(out)
        return out


class RTVSlo_Maker:
    """
    A class to create and train a regression model for predicting the number of comments on articles.
    The model can be linear, deep, or even better based on the specified class.
    It uses PyTorch for training and evaluation.
    Args:
        model_class (str): The type of model to use. Options are 'linear', 'deep', 'better', or 'even_better'.
        n_epochs (int): Number of epochs for training.
        lambda_ (float): Regularization parameter.
        batch_size (int): Size of each training batch.
        lr (float): Learning rate for the optimizer.
        patience (int): Number of epochs with no improvement after which training will be stopped.
    """
    
    def __init__(self, model_class='linear',n_epochs=30, lambda_=0.003, batch_size=250, lr=0.0001, patience=5):
        self.model_class = model_class
        self.n_epochs = n_epochs
        self.X_train = None
        self.y_train = None
        self.vectorizer = None
        self.topic_vectorizer = None
        self.auth_vectorizer = None
        self.date_encoder = None
        self.avg_authors_vectorizer = None
        self.avg_topics_vectorizer = None
        self.torch_model = None
        self.authors_avg_comments = None
        self.topics_avg_comments = None
        self.lambda_ = lambda_
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
    
    def set_model_class(self, model_class):
        """
        Set the model class for the regression model.
        Args:
            model_class (str): The type of model to use. Options are 'linear', 'deep', 'better', or 'even_better'.
        """

        if (model_class not in ['linear', 'deep', 'better', 'even_better']):
            raise ValueError("Invalid model class. Choose 'linear', 'deep', 'better', or 'even_better'.")
        else:
            self.model_class = model_class
        print(f"Model class set to: {self.model_class}")

    def initialize_model(self,imput_dim=22266):
        """
        Initialize the model based on the specified class.
        Args:
            imput_dim (int): The input dimension for the model.
        """

        if self.model_class == 'linear':
            self.torch_model = Linear(inputs=imput_dim)  # Replace 22266 with the correct input dimension
        elif self.model_class == 'deep':
            self.torch_model = DeepRegressor(input_dim=imput_dim)
        elif self.model_class == 'better':
            self.torch_model = BetterRegressor(input_dim=imput_dim)
        elif self.model_class == 'even_better':
            self.torch_model = EvenBetterRegressor(input_dim=imput_dim)
        elif self.model_class == 'simple_attention':
            self.torch_model = EvenBetterWithAttention(input_dim=imput_dim)
        else:
            raise ValueError(f"Invalid model class: {self.model_class}")
        
    def fit(self, train_data: list, val_data: list = None):
        """
        Train the regression model using the provided training data.
        Optionally, a validation set can be provided for early stopping.
        Args:
            train_data (list): List of dictionaries containing training data.
            val_data (list, optional): List of dictionaries containing validation data.
        """

        self.authors_avg_comments = authors_avg_comments_extract(train_data)
        self.topics_avg_comments =  topics_avg_comments_extract(train_data)
        #print("self.topics_avg_comments",self.topics_avg_comments)
        content, topics, authors, dates,topics_embeddings, avg_authors, avg_topics = extract(train_data,self.authors_avg_comments, self.topics_avg_comments)
        
        self.avg_authors_vectorizer = OneHotEncoder(categories='auto', sparse_output=False, handle_unknown='ignore')
        self.avg_topics_vectorizer = OneHotEncoder(categories='auto', sparse_output=False, handle_unknown='ignore')
        X_avg_authors = self.avg_authors_vectorizer.fit_transform(np.array(avg_authors).reshape(-1, 1))
        X_avg_topics = self.avg_topics_vectorizer.fit_transform(np.array(avg_topics).reshape(-1, 1))

        self.vectorizer = TfidfVectorizer(max_features=20000,max_df=0.90)
        X_text = self.vectorizer.fit_transform(content)
        #pca = PCA(n_components=2000)
        #X_text = self.pca.fit_transform(X_dense)
        
        #topics_emb = [np.mean(np.array(t), axis=0) for t in topics_embeddings]
        #X_topic_emb = np.vstack(topics_emb).astype(np.float32)
        self.topic_vectorizer = TfidfVectorizer(max_features=200)
        X_topic = self.topic_vectorizer.fit_transform(topics)

        self.auth_vectorizer = TfidfVectorizer(max_features=100)
        X_auth = self.auth_vectorizer.fit_transform(authors)

        self.date_encoder = OneHotEncoder(categories='auto', sparse_output=False, handle_unknown='ignore')
        #X_date = self.date_encoder.fit_transform(np.array(dates).reshape(-1, 1))
        dates = pd.to_datetime(dates)
        day = dates.dayofweek
        hours = dates.hour

        day_sin = np.sin(2 * np.pi * day / 7)
        day_cos = np.cos(2 * np.pi * day / 7)
        hour_sin = np.sin(2 * np.pi * hours / 24)
        hour_cos = np.cos(2 * np.pi * hours / 24)

        # Combine cyclic features into a single matrix
        X_date = np.stack([day_sin, day_cos, hour_sin, hour_cos], axis=1)


        X = sp.hstack([X_text, X_topic, X_auth, X_date, X_avg_authors, X_avg_topics ]).astype(np.float32).toarray()
        y = np.sqrt(np.array([d['n_comments'] for d in train_data]))
        #y = np.sqrt(np.array([d['n_comments'] for d in train_data]))

        self.X_train = X
        self.y_train = y
        print("types ", X_text.shape, type(X_text), X_topic.shape, type(X_topic), X_auth.shape, type(X_auth), X_date.shape, type(X_date))
        print("X shape", X.shape, "y shape", y.shape)
        
        #scaler = StandardScaler()
        #self.X_train = scaler.fit_transform(self.X_train)
    
        train_dataset = SparseDataset(self.X_train, self.y_train)

        # === VAL SET ===
        val_dataset = None
        if val_data:
            val_content, val_topics, val_authors, val_dates,val_topics_embeddings,avg_authors, avg_topics = extract(val_data, self.authors_avg_comments, self.topics_avg_comments)
            val_X_text = self.vectorizer.transform(val_content)
            #topics_emb = [np.mean(np.array(t), axis=0) for t in val_topics_embeddings]
            #val_X_topic_emb = np.vstack(topics_emb).astype(np.float32)
            val_X_topic = self.topic_vectorizer.transform(val_topics)
            val_X_avg_authors = self.avg_authors_vectorizer.transform(np.array(avg_authors).reshape(-1, 1))
            val_X_avg_topics = self.avg_topics_vectorizer.transform(np.array(avg_topics).reshape(-1, 1))
            val_X_auth = self.auth_vectorizer.transform(val_authors)
            #val_X_date = self.date_encoder.transform(np.array(val_dates).reshape(-1, 1))
            dates = pd.to_datetime(val_dates)
            day = dates.dayofweek
            hours = dates.hour

            day_sin = np.sin(2 * np.pi * day / 7)
            day_cos = np.cos(2 * np.pi * day / 7)
            hour_sin = np.sin(2 * np.pi * hours / 24)
            hour_cos = np.cos(2 * np.pi * hours / 24)

            # Combine cyclic features into a single matrix
            val_X_date = np.stack([day_sin, day_cos, hour_sin, hour_cos], axis=1)
            #print(val_X_text.shape, val_X_text.shape[0])
            #print(val_X_date.shape, val_X_date.shape[0])
            val_X = sp.hstack([val_X_text, val_X_topic, val_X_auth, val_X_date,val_X_avg_authors,val_X_avg_topics]).astype(np.float32).toarray()
            #log it 
            
            val_y = np.sqrt(np.array([d['n_comments'] for d in val_data]))
            val_dataset = dense_to_dataset(val_X, val_y)
        model_class = None
        if self.model_class == 'linear':
            model_class = Linear
        elif self.model_class == 'deep':
            model_class = DeepRegressor
        elif self.model_class == 'better':
            model_class = BetterRegressor
        elif self.model_class == 'even_better':
            model_class = EvenBetterRegressor
        elif self.model_class == 'simple_attention':
            print("Using simple attention model")
            model_class = EvenBetterWithAttention
        elif self.model_class == 'even_even_better':
            model_class = EvenEvenBetterRegressor
        elif self.model_class == 'wide':
            model_class = WideRegressor
        elif self.model_class == 'd2':
            model_class = DualBranchRegressor
        else:
            raise ValueError("Invalid model class. Choose 'linear', 'deep', or 'better'.")
       # model_class = Linear if self.model_class == 'linear' else DeepRegressor
        print("model class", model_class)
        self.torch_model = torch_fit(train_dataset, val_dataset=val_dataset, lambda_=self.lambda_, model_class=model_class, patience=self.patience, batch_size=self.batch_size, lr=self.lr, n_epochs=self.n_epochs)

    def predict(self, test_data: list, authors_avg_comments=None, topics_list=None,train_data=None):
        """
        Predict using the trained model on the test data.
        Args:
            test_data (list): List of dictionaries containing test data.
            authors_avg_comments (dict, optional): Dictionary mapping authors to their average comments.
            topics_list (dict, optional): Dictionary mapping topics to their average comments.
            train_data (list, optional): List of dictionaries containing training data for feature extraction.
        Returns:
            np.ndarray: Predicted values for the test data.
        """
        if self.authors_avg_comments is None or self.topics_avg_comments is None:
            self.authors_avg_comments = authors_avg_comments_extract(train_data)
            self.topics_avg_comments = topics_avg_comments_extract(train_data)
        content, topics, authors, dates,topics_embeddings,avg_authors, avg_topics = extract(test_data, self.authors_avg_comments, self.topics_avg_comments)
        #print()
        #print("content", content)
        X_text = self.vectorizer.transform(content)
       # X_text = self.pca.transform(X_text_dense)
       # topics_emb = [np.mean(np.array(t), axis=0) for t in topics_embeddings]
       # X_topic_emb = np.vstack(topics_emb).astype(np.float32)
        X_topic = self.topic_vectorizer.transform(topics)
        X_auth = self.auth_vectorizer.transform(authors)
        X_avg_authors = self.avg_authors_vectorizer.transform(np.array(avg_authors).reshape(-1, 1))
        X_avg_topics = self.avg_topics_vectorizer.transform(np.array(avg_topics).reshape(-1, 1))
        dates = pd.to_datetime(dates)
        day = dates.dayofweek
        hours = dates.hour

        day_sin = np.sin(2 * np.pi * day / 7)
        day_cos = np.cos(2 * np.pi * day / 7)
        hour_sin = np.sin(2 * np.pi * hours / 24)
        hour_cos = np.cos(2 * np.pi * hours / 24)

        # Combine cyclic features into a single matrix
        X_date = np.stack([day_sin, day_cos, hour_sin, hour_cos], axis=1)
        X = sp.hstack([X_text, X_topic, X_auth, X_date,X_avg_authors,X_avg_topics]).astype(np.float32)
        X_dense = X.toarray() if sp.issparse(X) else X
        #print("X shape", X.shape, "X_dense shape", X_dense.shape)
        return torch_predict(self.torch_model, dense_to_dataset(X_dense, np.zeros(X.shape[0])))

    


        


    def shap_explain(self, test_data, authors_avg_comments=None, topics_list=None, num_samples=10):
        # 1. Extract and transform features
        content, topics, authors, dates, topics_embeddings, avg_authors, avg_topics = extract(
            test_data, self.authors_avg_comments, self.topics_avg_comments
        )
        X_text = self.vectorizer.transform(content)
        X_topic = self.topic_vectorizer.transform(topics)
        X_auth = self.auth_vectorizer.transform(authors)
        X_avg_authors = self.avg_authors_vectorizer.transform(np.array(avg_authors).reshape(-1, 1))
        X_avg_topics = self.avg_topics_vectorizer.transform(np.array(avg_topics).reshape(-1, 1))

        dates = pd.to_datetime(dates)
        day = dates.dayofweek
        hours = dates.hour
        day_sin = np.sin(2 * np.pi * day / 7)
        day_cos = np.cos(2 * np.pi * day / 7)
        hour_sin = np.sin(2 * np.pi * hours / 24)
        hour_cos = np.cos(2 * np.pi * hours / 24)
        X_date = np.stack([day_sin, day_cos, hour_sin, hour_cos], axis=1)

        # Combine all features (to dense array)
        X_all = sp.hstack([
            X_text, X_topic, X_auth, X_date, X_avg_authors, X_avg_topics
        ]).astype(np.float32).toarray()

        X_sample = torch.tensor(X_all[:num_samples], dtype=torch.float32)

        # Define model prediction function for SHAP
        def model_forward(x_numpy):
            x_tensor = torch.tensor(x_numpy, dtype=torch.float32)
            with torch.no_grad():
                preds = self.torch_model(x_tensor)
                if isinstance(preds, torch.Tensor):
                    preds = preds.cpu().numpy()
                preds = preds.reshape(-1)  # Ensure it’s 1D
            return preds


        # Use KernelExplainer on reduced sample
        explainer = shap.KernelExplainer(model_forward, X_sample[:1].numpy())
        shap_values = explainer.shap_values(X_sample.numpy(), nsamples=100)

        # Aggregate feature importances by group
        feature_blocks = {
            "text": X_text.shape[1],
            "topic": X_topic.shape[1],
            "author": X_auth.shape[1],
            "date": X_date.shape[1],
            "avg_author": X_avg_authors.shape[1],
            "avg_topic": X_avg_topics.shape[1],
        }

        block_sums = []
        feature_names = []
        start = 0
        for name, size in feature_blocks.items():
            block_vals = np.abs(shap_values[:, start:start + size])
            block_shap = block_vals.sum()  # or .mean() depending on your choice
            print(f"{name}: shape={block_vals.shape}, shap_sum={block_shap}")
            block_sums.append(block_shap)
            feature_names.append(name)
            start += size


        # Plot bar chart
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.barh(feature_names, block_sums)
        plt.xlabel("Mean |SHAP value|")
        plt.title("Grouped Feature Importance")
        plt.tight_layout()
        plt.show()

        return shap_values, feature_names


    def shap_explain_for_text(self, test_data, authors_avg_comments=None, topics_list=None, num_samples=10):
        # 1. Extract and transform features
        content, topics, authors, dates, topics_embeddings, avg_authors, avg_topics = extract(
            test_data,self.authors_avg_comments, self.topics_avg_comments
        )
        X_text = self.vectorizer.transform(content)
        X_topic = self.topic_vectorizer.transform(topics)
        X_auth = self.auth_vectorizer.transform(authors)
        X_avg_authors = self.avg_authors_vectorizer.transform(np.array(avg_authors).reshape(-1, 1))
        X_avg_topics = self.avg_topics_vectorizer.transform(np.array(avg_topics).reshape(-1, 1))

        dates = pd.to_datetime(dates)
        day = dates.dayofweek
        hours = dates.hour
        day_sin = np.sin(2 * np.pi * day / 7)
        day_cos = np.cos(2 * np.pi * day / 7)
        hour_sin = np.sin(2 * np.pi * hours / 24)
        hour_cos = np.cos(2 * np.pi * hours / 24)
        X_date = np.stack([day_sin, day_cos, hour_sin, hour_cos], axis=1)

        # Combine all features (to dense array)
        X_all = sp.hstack([X_text, X_topic, X_auth, X_date, X_avg_authors, X_avg_topics]).astype(np.float32).toarray()

        X_sample = torch.tensor(X_all[:num_samples], dtype=torch.float32)

        # Define model prediction function for SHAP
        def model_forward(x_numpy):
            x_tensor = torch.tensor(x_numpy, dtype=torch.float32)
            with torch.no_grad():
                preds = self.torch_model(x_tensor)
                if isinstance(preds, torch.Tensor):
                    preds = preds.cpu().numpy()
                preds = preds.reshape(-1)  # Ensure it’s 1D
            return preds

        # Use KernelExplainer on reduced sample
        explainer = shap.KernelExplainer(model_forward, X_sample[:1].numpy())
        shap_values = explainer.shap_values(X_sample.numpy(), nsamples=100)

        # Aggregate feature importances by group
        feature_blocks = {
            "text": X_text.shape[1],
            "topic": X_topic.shape[1],
            "author": X_auth.shape[1],
            "date": X_date.shape[1],
            "avg_author": X_avg_authors.shape[1],
            "avg_topic": X_avg_topics.shape[1],
        }

        block_sums = []
        feature_names = []
        start = 0
        for name, size in feature_blocks.items():
            block_vals = np.abs(shap_values[:, start:start + size])
            block_shap = block_vals.sum()  # or .mean() depending on your choice
            block_sums.append(block_shap)
            feature_names.append(name)
            start += size

        # For text features (X_text), calculate SHAP values separately
        text_shap_values = np.abs(shap_values[:, :X_text.shape[1]])
        text_feature_importance = np.sum(text_shap_values, axis=0)  # Sum the SHAP values for each text feature

        # Sort features by importance
        sorted_indices = np.argsort(text_feature_importance)[::-1]  # Sort descending
        sorted_feature_names = [self.vectorizer.get_feature_names_out()[i] for i in sorted_indices]
        sorted_importance = text_feature_importance[sorted_indices]

        # Plot the most important text features
        plt.figure(figsize=(10, 6))
        plt.barh(sorted_feature_names[:20], sorted_importance[:20])  # Plot top 20 most important
        plt.xlabel('SHAP value (absolute sum)')
        plt.title('Top 20 Most Important Text Features (Based on SHAP values)')
        plt.tight_layout()
        plt.show()

        # Return the sorted features and their importance values for further analysis
        return sorted_feature_names[:20], sorted_importance[:20], shap_values






def torch_fit(train_dataset, val_dataset=None, lambda_=0.003, batch_size=250, lr=0.001, n_epochs=30,
              model_class=None, collate_fn=None, patience=5):
    """
    Train a PyTorch model using the provided training and validation datasets.
    Args:
        train_dataset (Dataset): The training dataset.
        val_dataset (Dataset, optional): The validation dataset.
        lambda_ (float): Regularization parameter.
        batch_size (int): Size of each training batch.
        lr (float): Learning rate for the optimizer.
        n_epochs (int): Number of epochs for training.
        model_class (nn.Module): The model class to be used for training.
        collate_fn (callable, optional): Function to collate data into batches.
        patience (int): Number of epochs with no improvement after which training will be stopped.
    """
    
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, shuffle=False, batch_size=batch_size, collate_fn=collate_fn) if val_dataset else None
    print(len(train_dataset), type(train_dataset[0]))
    input_dim = train_dataset[0][0].shape[0]
    
    model = model_class(input_dim).to(device)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=lambda_)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    loss_fn_val = torch.nn.HuberLoss()
    best_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None

    for epoch in range(n_epochs):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            #print(X.shape, y.shape)
            pred = model(X)
            loss = loss_fn(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            optimizer.step()
            optimizer.zero_grad()
        scheduler.step(loss)
        for param_group in optimizer.param_groups:
            print(f"Epoch {epoch+1} - Learning rate: {param_group['lr']}")

        if val_loader:
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for X, y in val_loader:
                    #print(X.shape, y.shape)  
                    X, y = X.to(device), y.to(device)
                    #print(X.shape)
                    #print(y.shape)
                    pred = model(X)
                    val_loss += loss_fn_val(pred ** 2, y ** 2).item()

            avg_val_loss = val_loss / len(val_loader)
            print(f"Epoch {epoch+1} - Validation Loss: {avg_val_loss:.6f}")

            if avg_val_loss < best_loss:
                best_loss = avg_val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break
        else:
            print(f"Epoch {epoch+1} complete.")

    if best_model_state:
        model.load_state_dict(best_model_state)

    return model





class RTVSlo:
    """
    A class to create and train multiple regression models for predicting the number of comments on articles.
    The models can be linear, deep, or even better based on the specified class.
    It uses PyTorch for training and evaluation.
    Args:
        model_classes (dict): Dictionary mapping model names to their respective classes.
        model_names (list): List of model names to be used.
        path (str): Path to save the models and vectorizers.
        n_epochs (int): Number of epochs for training.
        lambda_ (float): Regularization parameter.
        batch_size (int): Size of each training batch.
        lr (float): Learning rate for the optimizer.
        patience (int): Number of epochs with no improvement after which training will be stopped.
    """
    def __init__(self, model_classes, model_names, path="./", n_epochs=30, lambda_=0.003, batch_size=250, lr=0.0001, patience=5):
        self.model_classes = model_classes
        self.model_names = model_names
        self.path = path
        self.n_epochs = n_epochs
        self.lambda_ = lambda_
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.models = {}

        # Ensure the directory exists
        os.makedirs(self.path, exist_ok=True)

        # Load or initialize models
        for model_name in model_names:
            model_path = os.path.join(path, f"{model_name}.pt")
            vectorizer_path = os.path.join(path, f"{model_name}_vectorizers.pickle")
            model_class = model_classes.get(model_name)
            if not model_class:
                raise ValueError(f"Model class for {model_name} not found.")

            model = model_class  # Create an instance of RTVSlo_Maker
            if os.path.exists(model_path) and os.path.exists(vectorizer_path):
                print(f"Loading model and vectorizers for: {model_name}")
                model.initialize_model(22266)  # Ensure the model architecture is initialized
                model.torch_model.load_state_dict(torch.load(model_path))  # Load weights
                model.torch_model.eval()  # Set the model to evaluation mode
                with open(vectorizer_path, "rb") as f:
                    vectorizers = pickle.load(f)
                model.vectorizer = vectorizers["vectorizer_text"]
                model.topic_vectorizer = vectorizers["vectorizer_topics"]
                model.auth_vectorizer = vectorizers["vectorizer_authors"]
                model.avg_authors_vectorizer = vectorizers["vectorizer_avg_authors"]
                model.avg_topics_vectorizer = vectorizers["vectorizer_avg_topics"]
                model.date_encoder = vectorizers["vectorizer_date"]
                model.authors_avg_comments = vectorizers["authors_avg_comments"]
                model.topics_avg_comments = vectorizers["topics_avg_comments"]
            else:
                print(f"Creating new model: {model_name}")

            self.models[model_name] = model

    def fit(self, train_data, val_data=None):
        """
        Train all models using the provided training data.
        Optionally, a validation set can be provided for early stopping.
        Args:
            train_data (list): List of dictionaries containing training data.
            val_data (list, optional): List of dictionaries containing validation data.
        """

        self.validation_scores = {}
        for model_name, model in self.models.items():
            model_path = os.path.join(self.path, f"{model_name}.pt")
            vectorizer_path = os.path.join(self.path, f"{model_name}_vectorizers.pickle")

            # Skip training if the model already exists
            if os.path.exists(model_path) and os.path.exists(vectorizer_path):
                print(f"Model {model_name} already trained. Skipping training.")
                continue

            print(f"Fitting model: {model_name}")
            model.fit(train_data, val_data)

            # Save the model after training
            torch.save(model.torch_model.state_dict(), model_path)

            # Save vectorizers and additional data
            vectorizers = {
                "vectorizer_text": model.vectorizer,
                "vectorizer_topics": model.topic_vectorizer,
                "vectorizer_authors": model.auth_vectorizer,
                "vectorizer_avg_authors": model.avg_authors_vectorizer,
                "vectorizer_avg_topics": model.avg_topics_vectorizer,
                "vectorizer_date": model.date_encoder,
                "authors_avg_comments": model.authors_avg_comments,
                "topics_avg_comments": model.topics_avg_comments,
            }
            with open(vectorizer_path, "wb") as f:
                pickle.dump(vectorizers, f)

            # Evaluate on validation data to compute weights
            if val_data is None:
                print(f"No validation data provided for {model_name}. Setting weight to 1.")
                self.validation_scores[model_name] = 1
                continue
            val_predictions = model.predict(val_data)
            val_true = [d['n_comments'] for d in val_data]
            mae = np.mean(np.abs(np.array(val_true) - np.array(val_predictions)))
            self.validation_scores[model_name] = 1 / (mae + 1e-8)  # Inverse of MAE as weight
            
    def predict(self, test_data,train_data=None):
        """
        Predict using all models and return a weighted average of predictions.

        Args:
            test_data (list): Test data.

        Returns:
            np.ndarray: Weighted average predictions.
        """
        predictions = []
        weights = []
        for model_name, model in self.models.items():
            print(f"Predicting with model: {model_name}")
            preds = model.predict(test_data) ** 2
            predictions.append(preds)
            weights.append(self.validation_scores.get(model_name, 1))  # Default weight is 1 if not trained

        predictions = np.array(predictions)
        weights = np.array(weights)
        weighted_avg = np.average(predictions, axis=0, weights=weights)
        return weighted_avg.tolist()
    
def read_json_file(path):
    """
    Read a JSON file and return its content.
    Args:
        path (str): Path to the JSON file.
    Returns:
        dict: Parsed JSON data.
    """
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # Return the first 'num_entries' entries
        return data
    except Exception as e:
        print(f"Error reading the file: {e}")
        return None
    
def extract_topics(url):
    """
    Extract topics from the given URL.
    Args:
        url (str): The URL from which to extract topics.
    Returns:
        list: List of topics extracted from the URL.
    """
    # Remove protocol and domain
    path = url.replace("https://www.rtvslo.si/", "")
    parts = path.strip("/").split("/")
    
    # Remove the last part (article ID)
    if parts and parts[-1].isdigit():
        parts = parts[:-1]
    
    # Remove the article title (assumed to be second last part)
    if len(parts) > 1:
        parts = parts[:-1]
    
    return parts
    
if __name__ == "__main__":
    # Define model classes
    model_classes = {
        "even_better_1": RTVSlo_Maker(model_class='even_better'),
        "even_better_2": RTVSlo_Maker(model_class='even_better'),
        "even_better_3": RTVSlo_Maker(model_class='even_better'),
        "even_better_4": RTVSlo_Maker(model_class='even_better'),
        "even_better_5": RTVSlo_Maker(model_class='even_better'),  
        "even_better_6": RTVSlo_Maker(model_class='even_better'),
        "simple_attention_1": RTVSlo_Maker(model_class='simple_attention'),
        "simple_attention_2": RTVSlo_Maker(model_class='simple_attention'),
        "simple_attention_3": RTVSlo_Maker(model_class='simple_attention'),
        "simple_attention_4": RTVSlo_Maker(model_class='simple_attention'),
    }

    # Specify model names
    model_names = [
        "even_better_1",
        "even_better_2",
        "even_better_3",
        "even_better_4",
        "even_better_5",
        "even_better_6",
        "simple_attention_1",
        "simple_attention_2",
        "simple_attention_3",
        "simple_attention_4",
    ]

    # Initialize RTVSlo with the specified models
    rtvslo = RTVSlo(model_classes=model_classes, model_names=model_names, path="./data/models_test")
    path_train = '../../rtvslo_train.json.gz'
    path_test = '../../rtvslo_test.json.gz'
    train_embeddings_list = read_json_file(path_train)
    test_embeddings_list = read_json_file(path_test)
    for i in range(len(train_embeddings_list)):
        train_embeddings_list[i]['topics'] = extract_topics(train_embeddings_list[i]['url'])
        train_embeddings_list[i]['topics_embeddings'] = []
    for i in range(len(test_embeddings_list)):
        test_embeddings_list[i]['topics'] = extract_topics(test_embeddings_list[i]['url'])
        test_embeddings_list[i]['topics_embeddings'] = []
    
    # Fit models (will skip training if models already exist)
    rtvslo.fit(train_embeddings_list)

    # Predict using saved models
    predictions = rtvslo.predict(test_embeddings_list)
    #save predictions to a file
    output_path = 'predictions_t_test.txt'
    with open(output_path, 'w') as f:
        for pred in predictions:
            f.write(f"{pred}\n")
    print(f"Predictions saved to {output_path}")
    #print(predictions)
