
import threading

class Storage:
    def __init__(self, storage, width, learning_rate):
        self.storage = storage 
        self.width = width
        self.learning_rate = learning_rate
        self.lock = threading.Lock()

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
        for i in range(0, len(listofKeys)):
            total_list.append(self.sgd(listofKeys[i], listofGradients[i]))
        return total_list

    def range_update(self, listofKeys, listofGradients):
        total_list = []
        count = 0 
        for i in range(listofKeys[0], listofKeys[1]):
            total_list.append(self.sgd(i, listofGradients[count]))
            count += 1
        return total_list
