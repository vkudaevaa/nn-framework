class History:
    def __init__(self):
        self.history = {}

    def log(self, key, value):
        self.history.setdefault(key, []).append(value)

    def to_dict(self):
        return self.history
