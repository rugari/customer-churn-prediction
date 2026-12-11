from sklearn.model_selection import train_test_split

def split_train_val(X, y, test_size=0.3, random_state=123):
    # 70/30 stratified split (assignment)
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )