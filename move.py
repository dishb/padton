from gpiozero import OutputDevice
from time import sleep

def toggle_move():
    relay = OutputDevice(17)
    sleep(0.5)
    relay.on()

while True:
    input("Press enter for one press")
    toggle_move()
    print('sent')
