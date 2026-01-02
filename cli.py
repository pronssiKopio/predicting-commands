import torch.nn.functional as F
from torch import Tensor
from transformers import AutoTokenizer, AutoModel
import torch
import re



def average_pool(last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]



tokenizer = AutoTokenizer.from_pretrained("thenlper/gte-base")
model = AutoModel.from_pretrained("thenlper/gte-base")


currency = "euro"
electricity_unit = "kwh"
electricity_price = 0.1

user_input = ""
electricity_balance = 0

def confirmation(question):
        response = input(question + " (y/n):").strip().lower()
        if response == 'y':
            return True
        elif response == 'n':
            return False
        else:
            print("Invalid input! Please enter 'y' or 'n'.")

def get_price():
    return electricity_price

def print_price():
    print(f"Electricity price: {get_price()} {currency}/{electricity_unit}")

def get_balance():
    return electricity_balance

def add_to_balance(electricity_amount):
    global electricity_balance
    electricity_balance = electricity_balance + electricity_amount

def print_balance():
    print(f"Electricity balance: {get_balance()} {electricity_unit}")

def print_purchase_history():
    print("Purchases:\n 20 Nov 2024: 100 kwh for 10.0 euro")

def print_usage_history():
    print("Usage:\n 20 Nov 2024: 1.5 kwh (0.15 euro)\n 19 Nov 2024: 3 kwh (0.30 euro)")


def print_help():
    print(commands)

def exit_cli():
    pass

def calculate_electricity_amount_given_currency(currency_amount):
    return  currency_amount / get_price()

def calculate_price_given_electricity_amount(electricity_amount):
    return  electricity_amount * get_price()

def buy(currency_amount, electricity_amount):
    print_price()
    print_balance()
    confirmed = confirmation(f"Do you want to buy {electricity_amount} {electricity_unit} for {currency_amount} {currency} ")
    if confirmed:
        add_to_balance(electricity_amount)
        print_balance()

def buy_given_currency(currency_amount):
    electricity_amount = calculate_electricity_amount_given_currency(currency_amount)
    buy(currency_amount, electricity_amount)
    

def buy_given_electricity(electricity_amount):
    currency_amount = calculate_price_given_electricity_amount(electricity_amount)
    buy(currency_amount, electricity_amount)





def help():
    print("Available commands:")
    print(commands)

while user_input != "exit":
    user_input = input("Command: ")
    user_inputs = user_input.split()


    func_dict = {
        f"buy-{currency}": buy_given_currency,
        f"buy-{electricity_unit}": buy_given_electricity,
        "price": print_price,
        "balance": print_balance,
        "usage-history": print_usage_history,
        "purchase-history": print_purchase_history,
        "help": print_help,
        "exit": exit_cli
    }

    commands = list(func_dict.keys())
    commands_taking_number = [f"buy-{currency}", f"buy-{electricity_unit}"]


    number_pattern = r"\b\d+\.\d+|\b\d+\b"

    if user_inputs[0] in commands: 
        if len(user_inputs) > 1:
            number_match = re.search(number_pattern, user_inputs[1])
            if number_match: 
                first_number = float(number_match.group()) if '.' in number_match.group() else int(number_match.group())
                func_dict[user_inputs[0]](first_number)
        else:
            func_dict[user_inputs[0]]()
    else:
        all_texts = [user_input] + commands

        # Tokenize the input texts
        batch_dict = tokenizer(all_texts, max_length=512, padding=True, truncation=True, return_tensors='pt')

        outputs = model(**batch_dict)
        embeddings = average_pool(outputs.last_hidden_state, batch_dict['attention_mask'])

        embeddings = F.normalize(embeddings, p=2, dim=1)
        scores = (embeddings[:1] @ embeddings[1:].T)
        top_index = torch.argmax(scores, dim=1).item()
        top_command = commands[top_index]

        if top_command in commands_taking_number:
            number_match = re.search(number_pattern, user_input)
            first_number = float(number_match.group()) if '.' in number_match.group() else int(number_match.group())
            confirmed = confirmation(f"Did you mean: {top_command} {first_number}: ")
            if confirmed:
                func_dict[top_command](first_number)
        else:
            confirmed = confirmation(f"Did you mean: {top_command}: ")
            func_dict[top_command]()



    


