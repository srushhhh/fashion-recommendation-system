# 👗 Fashion Finder — AI Fashion Recommendation System

An AI-powered fashion recommendation system that understands natural-language fashion queries and recommends visually and semantically relevant products.

## 🚀 Demo

Fashion Finder allows users to search for products using natural language, for example:

- "black party dress"
- "blue denim jeans"
- "white casual sneakers"
- "casual summer outfit"

Users can also personalize recommendations using:

- Brand
- Colour
- Price range
- Minimum rating

---

## 🎯 Problem Statement

Traditional product search systems often depend on exact keyword matching.

For example, a search for:

> "blue denim jeans"

may fail to understand the semantic relationship between product descriptions.

This project uses semantic embeddings to understand the meaning of product information and match it with natural-language user queries.

---

## 🧠 Recommendation Approach

The recommendation pipeline consists of:

```text
Fashion Dataset
      ↓
Data Cleaning
      ↓
Feature Engineering
      ↓
Combined Product Features
      ↓
SentenceTransformer
      ↓
Vector Embeddings
      ↓
FAISS Similarity Search
      ↓
Product-Type Filtering
      ↓
User Preference Filters
      ↓
Top-K Recommendations