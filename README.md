# Primetrade-AI-assignment
Data Science Assignment
# 📊 Trader Behavior & Market Sentiment Analysis

## 🚀 Overview

This project analyzes how **market sentiment (Fear vs Greed)** impacts trader behavior and performance using historical trading data.

The goal is to:

* Understand how traders behave under different sentiment conditions
* Evaluate whether sentiment affects profitability
* Build simple predictive and segmentation models

---

## 📁 Dataset

* Trading data (~200K+ trades)
* Fear & Greed Index (daily sentiment)

---

## ⚙️ Key Steps

### 1. Data Preparation

* Cleaned and transformed raw trading data
* Converted timestamps to daily level
* Removed duplicates and handled missing values

### 2. Feature Engineering

Created key metrics:

* Daily PnL per trader
* Win rate
* Trade frequency
* Average trade size
* Long/Short ratio

---

## 📊 Analysis & Insights

### ✅ Insight 1 — Sentiment impacts performance

* Higher volatility in PnL during **Greed** phases
* More frequent losses during **Fear** phases

### ✅ Insight 2 — Behavior shifts with sentiment

* Traders take more trades and larger positions during Greed
* Long bias increases in Greed

### ✅ Insight 3 — More trading ≠ more profit

* High-frequency traders often underperform

### ✅ Insight 4 — Consistency beats aggression

* Stable traders outperform volatile traders

---

### Strategy Ideas

* Limit position size during Greed phases
* Reduce trading activity for inconsistent traders during Fear
* Focus on consistency over frequency


Hamza Dhariwala
