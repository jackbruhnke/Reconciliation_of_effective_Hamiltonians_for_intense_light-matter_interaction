from abc import ABC, abstractmethod

class EffectiveHamiltonianInterpolator(ABC):
    
    @abstractmethod
    def do_parameter_scan(self):
        pass

    @abstractmethod
    def interpolate(self):
        pass

    @abstractmethod
    def scan_and_interpolate(self):
        pass

    @abstractmethod
    def evaluate_singlepoint(self):
        pass

    @abstractmethod
    def evaluate_bulk(self):
        pass