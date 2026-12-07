
def classify_urgency(packet):

    # Critical environmental conditions
    if (
        packet.temperature >= 45
        and packet.humidity <= 20
        and packet.wind_speed >= 15
    ):
        return 2

    # Warning environmental conditions
    elif (
        packet.temperature >= 35
        and packet.humidity <= 35
    ):
        return 1

    # Normal environmental conditions
    else:
        return 0
