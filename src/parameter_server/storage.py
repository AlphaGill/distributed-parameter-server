
import threading

class Storage:
    def __init__(self, storage, width, learning_rate, rule=None):
        self.storage = storage 
        self.width = width
        self.learning_rate = learning_rate
        self.lock = threading.Lock()
        self.rule = rule 

    def getValue(self, keyValue):
        for key in self.storage:
            if key == keyValue:
                return self.storage.get(keyValue)

        return self.default_returnback()

    def default_returnback(self):
        x = [0.0] * self.width
        return x

    def getValueKeys(self,keyValues):
        count = len(keyValues)
        x = []
        for i in range(0, count):
            x.append(self.getValue(keyValues[i]))
        return x
    
    def getrangeofKeys(self, keyValues):
        x = []
        for i in range(keyValues[0], keyValues[1]):
            x.append(self.getValue(i))
        return x

    def aggregate(self, listOfUpdate):
        total = [0.0] * self.width
        for i in range(0, len(listOfUpdate)):
            for j in range(0, self.width):
                total[j] += listOfUpdate[i][j]
        return total

    def sgd(self, key, aggregateValues):
        total = self.aggregate(aggregateValues)
        with self.lock:
            value = [0.0] * self.width
            new_calculation = [0.0] * self.width
            for i in range(0, self.width):
                value[i] = self.learning_rate * float(total[i])
                new_calculation[i] = self.getValue(key)[i] - value[i]

            self.storage[key] = new_calculation
            return new_calculation

    def multi_key_update (self, listofKeys, listofGradients):
        total_list = []
        if self.rule is None:
            for i in range(0, len(listofKeys)):
                total_list.append(self.sgd(listofKeys[i], listofGradients[i]))
            return total_list
        else:
            for i in range(0, len(listofKeys)):
                with self.lock:
                    new_value = self.rule(listofKeys[i], listofGradients[i])
                    self.storage[listofKeys[i]] = new_value
                    total_list.append(new_value)
            return total_list

    def range_update(self, listofKeys, listofGradients):
        total_list = []
        count = 0 
        if self.rule is None:
            for i in range(listofKeys[0], listofKeys[1]):
                total_list.append(self.sgd(i, listofGradients[count]))
                count += 1
            return total_list
        else:
            for i in range(listofKeys[0], listofKeys[1]):
                with self.lock:
                    new_value = self.rule(i, listofGradients[count])
                    self.storage[i] = new_value
                    total_list.append(new_value)
                count += 1
            return total_list

if __name__ == "__main__":
    def custom_rule(key, gradients):
        old_value = myStorage.getValue(key)
        total = myStorage.aggregate(gradients)

        return [
            old_value[i] + total[i]
            for i in range(myStorage.width)
        ]

    myStorage = Storage({10: [13.0, 15.0]}, 2, 0.1, rule=custom_rule)

    print(myStorage.range_update(
        [10, 12],
        [
            [[2.0, 4.0]],
            [[3.0, 5.0]]
        ]
    ))

    print(myStorage.getValueKeys([10, 11]))
