#include <iostream>
using namespace std;

class SmartLight {
public:
    virtual void turnOn() = 0;
    virtual ~SmartLight() {}
};

class SmartSpeaker {
public:
    virtual void play() = 0;
    virtual ~SmartSpeaker() {}
};


class GoogleSmartLight : public SmartLight {
public:
    void turnOn() override { cout << "Google Light ON" << endl; }
};

class GoogleSmartSpeaker : public SmartSpeaker {
public:
    void play() override { cout << "Google Speaker playing" << endl; }
};

// ---------- Alexa Products ----------
class AlexaSmartLight : public SmartLight {
public:
    void turnOn() override { cout << "Alexa Light ON" << endl; }
};

class AlexaSmartSpeaker : public SmartSpeaker {
public:
    void play() override { cout << "Alexa Speaker playing" << endl; }
};


class SmartHomeFactory {
public:
    virtual SmartLight* createLight() = 0;
    virtual SmartSpeaker* createSpeaker() = 0;
    virtual ~SmartHomeFactory() {}
};


class GoogleHomeFactory : public SmartHomeFactory {
public:
    SmartLight* createLight() override { return new GoogleSmartLight(); }
    SmartSpeaker* createSpeaker() override { return new GoogleSmartSpeaker(); }
};

class AlexaFactory : public SmartHomeFactory {
public:
    SmartLight* createLight() override { return new AlexaSmartLight(); }
    SmartSpeaker* createSpeaker() override { return new AlexaSmartSpeaker(); }
};


void demonstrate(SmartHomeFactory* factory) {
    SmartLight* light = factory->createLight();
    SmartSpeaker* speaker = factory->createSpeaker();

    light->turnOn();
    speaker->play();

    delete light;
    delete speaker;
}

int main() {
    int choice = 0;

    do {
        cout << endl << "Smart Home Menu" << endl;
        cout << "1. Google Home" << endl;
        cout << "2. Amazon Alexa" << endl;
        cout << "3. Exit" << endl;
        cout << "Enter your choice: ";

        if (!(cin >> choice)) {
            cin.clear();
            cin.ignore(1000, '\n');
            cout << "Invalid input! Enter 1, 2, or 3." << endl;
            choice = 0;
            continue;
        }

        SmartHomeFactory* factory = NULL;

        switch (choice) {
            case 1:
                factory = new GoogleHomeFactory();
                demonstrate(factory);
                delete factory;
                break;
            case 2:
                factory = new AlexaFactory();
                demonstrate(factory);
                delete factory;
                break;
            case 3:
                cout << "Goodbye!" << endl;
                break;
            default:
                cout << "Invalid choice! Enter 1, 2, or 3." << endl;
        }
    } while (choice != 3);

    return 0;
}