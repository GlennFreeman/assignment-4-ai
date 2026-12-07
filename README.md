For our last assignment, we are going to build an AI-poweredtm cloud web service! While this will be a simple service due to the limitations of our free accounts, it should still be helpful in you understanding how these systems work.

You will do the following:

1) Follow [this tutorial](https://medium.com/@officialbishtpratham/cat-vs-dog-image-classification-using-cnn-a29aab7ba9b9) to develop a CNN model that classifies whether an image is a picture of a dog or a cat. The updated URL for the dataset is https://www.kaggle.com/datasets/salader/dogsvscats

2) After completing your training and testing, you'll need to save your model so we can use it in our service. Code and explanations on how to do this can be found [here](https://www.geeksforgeeks.org/machine-learning/save-and-load-models-in-tensorflow/).

3) Locally, develop a service using Flask that loads the model, receives an image from the user (either as a binary file or base64-encoded text that is converted to an image server-side), sends the image to the model (via TensorFlow's predict function), and retrieves the label from the model that is returned to the requesting user.

4) Add applicable security checks for user input (e.g. what happens if the image is invalid, or the conversion fails, or the image is the wrong dimensions, or... )?

5) Create a local web client that allows users to upload an image to the server, then displays the label that's received.

6) Upload your model, server-side code, and web client to your cloud platform, and verify they work correctly.
**NOTE:** If you have issues with this due to the limitations of the free cloud account, let me know ASAP.

7) Update your resume to highlight that you have built an AI-powered cloud web service.

Deliverables

Link to your **public** GitHub repo with your code
Link to your **public**, active web client with a functional service
Your trained model uploaded to D2L
(Optional) Your revised resume highlighting your new skill