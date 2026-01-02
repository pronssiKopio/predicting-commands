# predicting-commands
Command language for pre-paid electricity in low-resource communities 
The command line user interface has the following commands: 

    buy-euro N – N is the amount of euros used to buy electricity 
    buy-kwh N – N is the amount of electricity bought 
    price – displays the electricity price 
    balance – displays the electricity balance 
    usage-history – displays daily statistics of usage 
    purchase-history – shows a listing of purchases 
    help – list available commands 
    exit – exits the command line interface 

 

This command language was designed following the Smith-Nosier guidlines. Commands require minimal user actions to accomplish the tasks, only when buying electricity the program asks for a confirmation, because it is considered a destructive action. In this case, the options are “y” for yes and “n” for no. To allow users to buy both declaring either the amount of money used or the amount of electricity, two separate commands were created. The users are assumed to be beginner level because they have just been connected to the Fusion Grid, why the most commands are quite simple. Also, in case of an electricity outage, the system would notify the users about this (not included in the demo). 

 

Additionally, because the users are assumed to be beginner level, the prototype includes experimental use of word embeddings to get the right command in case of typos or even use of natural language. Word embeddings are numeric representations of the meaning of a piece of text in relation to other texts in some corpus, that was used to train the embedding model. In case of a command that is not in the designed language, the distance between the user input embedding and each command’s embedding is calculated and the closest command is returned to the user for y/n approval. The model used for calculating embeddinds and their distances is GTE. 
