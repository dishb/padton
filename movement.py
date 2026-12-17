from gpiozero import OutputDevice
from time import sleep

while True:
    input("Press enter for one press")
    relay = OutputDevice(17)
    sleep(0.5)
    relay.close()
    print('sent')
