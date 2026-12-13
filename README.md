# XGBoost for Regression Predictive Modeling and Time Series Analysis

This repo contains the code provided by the authors as Jupyter Notebooks, and the code I use to work through its examples. As much as possible I do everything with polars dataframes, marimo notebooks,
and plotly visualizations. I also use the latest versions of all required libraries.

## About the book
XGBoost offers a powerful solution for regression and time series analysis, enabling you to build accurate and efficient predictive models. In this book, the authors draw on their combined experience of 40+ years in the semiconductor industry to help you harness the full potential of XGBoost, from understanding its core concepts to implementing real-world applications.

This book covers the following exciting features: 
* Build a strong, intuitive understanding of the XGBoost algorithm and its benefits
* Implement XGBoost using the Python API for practical applications
* Evaluate model performance using appropriate metrics
* Deploy XGBoost models into production environments
* Handle complex datasets and extract valuable insights
* Gain practical experience in feature engineering, feature selection, and categorical encoding

**Following is what you need for this book:**
This book is for data scientists, machine learning practitioners, analysts, and professionals interested in predictive modeling and time series analysis. Basic coding knowledge and familiarity with Python, GitHub, and other DevOps tools are required.

With the following software list you can run all code files present in the book (Chapter 1-13).

### Software List (what I use as of December 13, 2026)

| Software | My Versions | Book Versions |
| --- | --- | --- |
| Python | 3.15.2 | 3.9 |
| XGBoost | 3.4.1 | 1.7.3 |
| scikit-learn | 1.18.1 | 1.2.2 |
| numpy | 2.5.5 | 1.21.5 |
| marimo notebook | 0.23.0 | not used |
| polars | 2.2.0 | not used |
| plotly | 7.2 | not used |
| VS-Code | 1.149 | not used |

## The Book's Authors
**Partha Pritam Deka** is a data science leader with 15+ years of experience in semiconductor supply chain and manufacturing. As a senior staff engineer at Intel, he has led AI and machine learning teams, achieving significant cost savings and optimizations. He and his team developed a computer vision system that improved Intel’s logistics, earning CSCMP Innovation Award finalist recognition. An active AI community member, Partha is a senior IEEE member and speaker at Intel’s AI Everywhere conference. He also reviews for NeurIPS, contributing to AI and analytics in semiconductor manufacturing.

**Joyce Weiner** is a principal engineer with Intel Corporation. She has over 25 years of experience in the semiconductor industry, having worked in fabrication, assembly and testing, and design. Since the early 2000s, she has deployed applications that use machine learning. Joyce is a black belt in Lean Six Sigma and her area of technical expertise is the application of data science to improve efficiency. She has a BS in Physics from Rensselaer Polytechnic Institute and an MS in Optical Sciences from the University of Arizona.


Welcome to the **XGBoost for Regression Predictive Modeling and Time Series Analysis** repository. This repository contains practical code examples, data, and resources to accompany the book on utilizing XGBoost for regression and time series forecasting tasks. The book explores foundational to advanced techniques, providing readers with tools to understand, develop, and deploy XGBoost models effectively.

## Table of Contents

- [Introduction](#introduction)
- [Setup and Installation](#setup-and-installation)
- [Repository Structure](#repository-structure)
- [Usage](#usage)
- [Authors](#authors)
- [Contributing](#contributing)
- [License](#license)

## Introduction

This repository includes code and supplementary resources for the chapters in the book, covering topics such as:
- Fundamentals of XGBoost and its application in predictive modeling
- Techniques for time series forecasting with XGBoost
- Feature engineering, interpretability, and model deployment
- Practical examples using real-world datasets for hands-on learning

This repository serves as a companion to the book, helping practitioners and researchers deepen their understanding of XGBoost.

### Chapter-Specific Environment for Chapter 10

Please note that **Chapter 10** has additional or specific dependencies that require a separate environment setup. Follow the instructions in the `ch10` folder's README or setup script to create and activate this specialized environment.

## Repository Structure

Each chapter directory (`ch02`, `ch04`, etc.) corresponds to a chapter in the book and contains the relevant code and datasets.

- `ch02`, `ch04`, `ch05`, ... : Chapter directories with practical examples and exercises
- `ch10`: Contains additional setup instructions specific to Chapter 10, please refer to Chapter10_Environment_Setup_Instructions.txt file for setting up  the python enviroment
- `LICENSE`: License information for the repository

## Usage

Each chapter's code can be executed individually. 

## Authors

- **Partha Pritam Deka**
- **Joyce Weiner**

## Contributing

Contributions to enhance and expand this repository are welcome. Please submit a pull request with a description of your changes.

## License

This repository is licensed under the terms specified in the `LICENSE` file. Please refer to it for more information.

---

Happy modeling! For further details and explanations, refer to the book accompanying this repository.
