i alayws  belived that the learning and moving forwared is not a stright process or path just keep pushing is what i belive iin this file i will wirte my journy during the dev of this project what it made for 
document the process not plan or results the in middle process of this project cause it mush valiable as the fginal result i will wirte in it all my strugglers learnes thougths in a messy way not organised 

the tragets that i am willing to achive 

build fully automated pipline for a MLops as it have to be 


i am looking in this project  to build a ully ML piline for mid teams where i will try do the best prcetices and make it realble for long terms and easy to modify and combien what i learn on the MLops in one single pice DVC , Mlflow , distrbuted training , model infrance and auto deploy ci cd  , model retrain process and features store and model optimisations 

i setup the project files and now i am configuring DVC with aa cloud bucket 
finished seting UP dvc faced some probelms with dvc cli tool versions and configurations keys and access on backblaze 


what next is setting up MLflow with backbalze  also i am woundering if its better to make the MLflow insatnce slefhosted or put it in dedicated server 
when i thought about it each team memeber have its owen Mlflow instance working then conect them all to the one buckt is not good option at all cause it will live inside the team machines and the infrance backend will need to fetch the newest model from what insatnce ? beside that the buckt update and read and wirte can do more probelms so i will go with one separeated instance that  all team conetc to it it will be decoupled from the resat of the app so if the training process or the backebnd get down it will stay standing and used to recover the backend model 


i finisehd setting up the MLflow server i used 3 partie provider Dagshub i did setup the repo and tokens tested it it work fine i chose it so it stand alone so my registyr doisne get effected byt the rest of the app + free trial 

what i am woundering now is the next step there is a lot to do next idk to start with what i will find out 


i added a seeding data just to build the app around it but i will tyr my best make this project moduler as possible so it can be used on other cases  


the piline i tryed to made it componenet based so each part can be easly modifyed and adapet  to diffrent models types 

i added the training and the eval tunning and benchmarks 
i made the benchmarks worke beore the actaul training so we can test and bechmark the architect if its fit the resource cap interms of cpu and ram use and the model infrance time that get the non trained model and optilise it befor ethe long havey training process 

for now there is so many addtional thingi can added to the project but i will avoide them my main target from it is apply all what i kown and the tools concepts of the Mlops in one pice 

like each time i try to get new step i think of so many details messied like the perprocessing and how it  have to be implemneted and exported to the pipline 
the hardware comaptibitly betwen the training and the infrace when it come to the optimisatioin spiliy tenssrt if done  in that case it has to be removed to the infrace server and added as a init server task or in the shadow while the main one still running 
for the perprocessing there is somany aproaches so idk what to choose but i didnt forget it in the pipline it very importern and move side by side with the trainign but for now i will skip it 
addtional thing is how i am gonna track all the pipline steps i was thinking of qirlow but its so over kill for my use case i think Mlflow server can do the job spicliyt it can track each part of the pipline train optimise tune output art effect i will searsh for that and conirme but my biggest consert is when some steps fail mlflow can handel them or a revive them at all should i cover this case also ? 
also ne o the thing that confusing me is the hyper parameters where should i deiefnd them spicliy they change by the pipline so idk 


i searshed today about the orchetration first of all i thought about useing DVC piplines but it so limited cause if the server failed it go with (not every thing it can wirte on the disk) and the my main reason for not using it is the human in the loop lets say the benchmarks o the new architect are so slow i dont want the training to run on a dead architect so ater the bench marks a human in the loop will validate it (thinking o making it optional think based on the run configs ) cause not all the trains need a human in the loop 