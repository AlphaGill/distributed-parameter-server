class Custom_rule:

    def __init__(self, storage):
        self.storage = storage

    def add(self, keys, aggregateValues):
        total = self.storage.aggregate(aggregateValues)
        new_list = [0.0] * len(total)
        for i in range(0, len(total)):
            new_list[i] = self.storage.getValue(keys)[i] + total[i]
        return new_list

    def multiply(self, keys, aggregateValues):
        total = self.storage.aggregate(aggregateValues)
        new_list = [0.0] * len(total)
        for i in range(0, len(total)):
            new_list[i] = self.storage.getValue(keys)[i] * total[i]
        return new_list
