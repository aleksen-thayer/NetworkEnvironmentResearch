
from dataclasses import dataclass
from typing import Optional


@dataclass
class Packet:

    packet_id: int
    sensor_id: int
    arrival_time: float

    # Environmental measurements
    temperature: float
    humidity: float
    wind_speed: float
    previous_temperature: float
    temperature_change: float
    humidity_change: float

    # Urgency information
    urgency: int
    predicted_urgency: Optional[int] = None

    # Transmission information
    transmission_start: Optional[float] = None
    delivery_time: Optional[float] = None
    delivered: bool = False
    dropped: bool = False

    def get_delay(self):
        if self.delivery_time is not None:
            return self.delivery_time - self.arrival_time
        return None

    def get_queue_delay(self):
        if self.transmission_start is not None:
            return self.transmission_start - self.arrival_time
        return None
