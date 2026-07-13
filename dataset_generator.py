import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Define templates for spam emails
spam_subjects = [
    "URGENT: Claim your free gift card now!",
    "Congratulations! You won the weekly lottery prize!",
    "Double your income working from home today",
    "Special discount on replica watches, pills, and online pharmacy",
    "Earn money fast with this simple secret",
    "Verify your bank account details immediately",
    "Get cheap credit cards and loans with zero interest!",
    "Exclusive deal: Save 90% on luxury handbags",
    "Meet single people in your neighborhood tonight",
    "Boost your website traffic with our SEO tool"
]

spam_bodies = [
    "Click this link to claim your reward of $1000. Limited time offer, act now!",
    "You have been selected as our lucky winner! Direct message us with your details.",
    "No experience needed. Start making cash instantly from your living room.",
    "High quality, low prices. Free shipping on all orders over $50.",
    "Guaranteed returns on investment. Join thousands of successful members today.",
    "We detected unusual login activity on your profile. Please confirm your password.",
    "Apply now for instant approval. No credit check required, low interest rates.",
    "Don't miss this one-time opportunity. Sale ends tonight, buy now!",
    "Safe, secure, and fun. Click here to create your free account today.",
    "Rank #1 on search engines. Sign up for a free trial now."
]

# Define templates for ham (legitimate) emails
ham_subjects = [
    "Notes from today's team meeting",
    "Project status update and next steps",
    "Lunch plans for tomorrow?",
    "Question regarding the upcoming homework assignment",
    "Draft for the marketing campaign review",
    "Your appointment has been confirmed",
    "Weekly newsletter: Tips for Python programming",
    "Did you see the announcement about the exam?",
    "Resume feedback and interview preparation",
    "Can you review this code pull request?"
]

ham_bodies = [
    "Hi team, here is a quick summary of what we discussed. Let me know if you have questions.",
    "We are on track to finish phase 1 by Friday. Let's sync up tomorrow morning.",
    "Hey! Are you free to grab tacos or sandwiches around 12:30 PM?",
    "Professor, I was wondering if we could get an extension on the coding assignment.",
    "Attached is the slide deck. Please leave comments directly in the document.",
    "Your booking for Thursday at 3:00 PM is all set. See you then!",
    "In this issue, we explore advanced list comprehensions and pandas tips.",
    "The midterm exam will cover chapters 1 through 4. Good luck studying!",
    "I looked over your CV. It looks great, just add more detail about your final project.",
    "I left a few comments on the GitHub PR. Overall the implementation looks solid."
]

# Generate 400 records (200 spam, 200 ham)
data = []

# Generate spam records
for i in range(200):
    subj = random.choice(spam_subjects)
    body = random.choice(spam_bodies)
    # Add minor variations to make text more unique
    variation = f" (Ref ID: {random.randint(1000, 9999)})" if random.random() > 0.5 else ""
    email_text = f"Subject: {subj}\n\n{body}{variation}"
    data.append({"email_text": email_text, "is_spam": 1})

# Generate ham records
for i in range(200):
    subj = random.choice(ham_subjects)
    body = random.choice(ham_bodies)
    # Add minor variations
    variation = f" - Thanks, {random.choice(['John', 'Sarah', 'Alex', 'Emily'])}" if random.random() > 0.5 else ""
    email_text = f"Subject: {subj}\n\n{body}{variation}"
    data.append({"email_text": email_text, "is_spam": 0})

# Create DataFrame
df = pd.DataFrame(data)

# Shuffle the dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Introduce 5-10% missing values (nan) randomly in email_text
# We will use exactly 8% missing values, which is 32 records
missing_indices = np.random.choice(df.index, size=32, replace=False)
df.loc[missing_indices, "email_text"] = np.nan

# Save to CSV
output_path = "email_dataset.csv"
df.to_csv(output_path, index=False)

print(f"Generated {len(df)} records.")
print(f"Spam count: {sum(df['is_spam'] == 1)}")
print(f"Ham count: {sum(df['is_spam'] == 0)}")
print(f"Missing values in email_text: {df['email_text'].isnull().sum()} ({df['email_text'].isnull().mean() * 100:.1f}%)")
print(f"Dataset saved to: {output_path}")
