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

ok i decide to go with prefect to run and track my piplines not DVC very baseic and dont handel human in the loop  and not airflow so havy for project conatin one pipline or 2

also will add a selfhosted runner to run my tasks on a deddicated server for training

now my next step is setting itup and modify the builided componenets to match prefect

i am thinking of keeping it every componenet file dedecitaed only for the compoenent task and in the pipline where every thing orchetaets not deifnf them scatterd in each copmponenet file and it will be more easy to deife what input meta data for each step what it need

curntly i am adding the fetching data componenet and think if i should make it insid ethe docker img build or outside of it via prefect hmmmm prefetc is better option cause it not will make the img build time longer and (it will take the same time in prefect or docker build but in my case i dont think it will made that big diff but doing it in prefect is more clean like all te pipline steps mive in one palce and tracked easly if the s3 buckt probelm  happen )

so i will make it as a script DVC pull data of the hash realted to the commit

curntly my train coinfigs are all mixed in one file soone or later it will be mess there is mix in it betwen the paramter and the access i will change it later

i combiend every thing togather built designed how each componenet will work get and give and give claude the task off glue them all togather or project like this i see that the architecte and the compoenents desgine is more importent then the code (still importent code part )
the fact that each componenet i created it only by baseic LLM chat (not coding agent ) and glued them by claude is good signe gor me

now i am testing the glued pipline separtly when i insih it i will go to the next step  setting up the selhosted runner and the Docker file for it so i can test it like in a real VPs on my machine

curntly the project moving well on the automated part but not well on the expiremnting so i will try to handel that part also or should i keep it dedeciated only for one purpuse like the expirmentring usely happen on notebooks

now starting with some conigureation o the slefhosted runner first of all i am in windows so i will have to use WSL for that

i found out that there is a selfhosted ruinner on native windows so why not
but there somthing in my head like why i am gonna need it self hosted runner or may be i dont get the full img
i will recheck it and explain the conflict
like if i am doing a self hosetd runner it have to the job so now i have 2 options
either make the havy work part of the CI in the runner or separeat ethem and use git runner as a dispatcher only when a merge happen it send a trigger to the training server to satrt the pipline and then in the endf of it the server send a trigger to the runner to do the deployment part
i will check the rtade off betwen 2 aproches and if they are valid or not
both are valid and can be used each one have its use cases for me i will go with simple and cleaner  spearte the trainign from the runner
i will use the defuelt runner as a trigger and the training one my server

ok ok things escelated little now i am figuring out a safe way to conect the github runner with my server even by a webhook (have to do some extra securty things ) or a SSH with tailscale so the runner directly ecxute the comands on my server

i will go with the SSH aproach

after long time of configurations of taiscail and ssh keys i start get familairy with them i created the first testing workflow  it faild and thats good for me i will find the issue nd fix it

i spent 2 h fixing the conection

i setp the tailscail groups and Oauth it was good concept and makeing our netwrok conection as a tunel and setup policys of what machines can and cant comunicat in tailscail it showed me there is mush in tailscial then i thought it was good  to get look on it  then after the tail scail setup worked

the SSH were most of the issue comes as didint expxect i sepnt time in it more  the mian issue that i faced in it is the windows policys where it look on the Admin groud authrized keys not the users as i used to do  it took me time to find this out but yeah   we move to the next

ok next  to test the full pipline

work on the docker img build

i tried the pipline again it fialed i think its cause of the my phone hotspot insted of useing ethernate cable as i used to it effeted the netwrok with tailscail

now for the next step is after training the modle and saveing it in the registery it will have to be fetched and deployed the question is  how the others know that new model is saved  there is so many options  ML low based onces or additional step in the pipline  want to sse them all and each one what they offre to me

i can use Mlflow trigger or trigger a envvet on github to start deployment pipline after finwiof the last worklow step or  additional step on the preect pipline for deplyment  i will go with github option cause it will be more clean to separte the 2 workflows and keep them on github not each one on its platorme + to make it more fflexible for teams to use it

it will be as mention next after the python last task end i add other one to sent a triigger to the github to satrt a newer pipline where it deploy the model  the thing i can separte them the training rom the deploy servers but i will voide the extra work by doing them both on the same machine after they work i will do it on my labtop for deployment  but it easy to modify just change in the workkow file and the secret vars

i will strat building the backend of it

finsihed building the backend i made it simple but applyed some optimisation technics like loading the onnx session ad fast api state so the model dont have to be laoded each call and the offfline otpimisation despite  it  will not befite that mush cause it save the optimised model in the cash and the model is in docker sateless so if the conatiner failed it will have ti run the defult optimisations again and not befite from the ofline it can useull if we add in the same backend multi insatnces for each core or if the model we saw its been used little we can offload it and realod it when it require it will be betwen deal  the time and coast of running it on idl  beside that i made the configs shared bwten the train and infrance so no miss underastdning or conflkict can happen (reduce them not remove them )

for the next stape i will try apply complex deplyment like A B tetsing with nginx manualy i konw we can do that via K8 or orthers tools but i want to apply it so i get clear idea about it

for the ngninx part i will take my time learniong and practising it by doing separeted tests and steups from this project so the it be more easy and clear for me then back to this

my plan for it will be

use nginx x setup canary deployment  mixing it and a script so we can increes the % of the new and older version over time

some things i have to istablish  is if i wanted to stop it how am gonna handel the roll out
the differention betwen request by machine , cookie , request

for the diffrention i will go with req id since my app is only serveing it wont effect me that mush doing it dispate in real cases its not at all cause of the data realted and the difrent taht can happen to it

i am gfoing with canary deployemn t i know i can load mor ethen one model it to the bakcend but i want to simulate close to real cases even tho this is also possible but not commun

what is wooriying me ios the rolle out where and how if the deplyemnt are not working well or wanted to stop it  the roll back will be aslo a simple script rest the ngix file + kill the process of incress it  i will make it as a script then it can be lunshed based from any palce github workflow or api endpoint

so the full deployemnt will be as this
nginx defiend how to diffenti betwen trafic by requerst ID and the % of separtion

ok  then a cron script read env of the time and step size and keep increes the conf file of ngnix

and for the roll out other script that kill the process of increes and setp the trafic to 100% , 0 then kill the docker img of the B version

and in the docker compose file we defien the canary A and B by tages not ports (they sawp ports each time so by tag  is better )

then wghen the canary hit 100% we do swaping  where we kill the A version  and change tags of them and update the config file

in the compose file we defient the canary A and B

i was thinking the model should be ffetch from the regityr during the img build or beore i think i will go with before so the build time dosnt go long only for model downloiad

and the modle will be a volume so we optimise the img  build time to the max

 i linked them

now i am adding the loggin and monitoring simple one didnt go to mush details i used them only to say they exsist in the project and aware of thier use and importence  i am gonna be honest i got tierd of thie project for those 60 days i think i am exsisting to end it so didint focus as the rest o the parts on them

afte rfinsihing all of that i can start wokring on the Distrubuted training

to reframe the things this is a personal project to apply conepcts i learned

to this point every thing avoided to be over engniering as possible based on my konwlage and view during the dev of this project

for the DDP part i want to add it as extra thing not nessery  so no one come to me and start yapping about the over egniniering

one thing i just remmbered i didnt hande the fails during training its just fail and satrt over when i reste it  with perfect

for the reatirn pipline line

it will be as this

model with its meta data is running in infrace then we run it like a the firs one just we satrt from the already saved copy of it in torch format  the thing is the data weher to save it and what to saved in my conetxt i can use a cloud buckt or a features store ahndeling the data collection is not my task how we fill them so i will skip them

then after that we use the exsisting deployment piplne since most of the composntes are sparaeted well they can be re used

i will avoide it for now want to realse the project as it is (the only messing pice is the DDP  i will chose to go deep in it then do it as it should rather then doing it on hight levl knowlage  like i can do it but want to explore it more )


for now i will pusblish it as it is and then i will add what missing  

till now what missiing  the retraing pipline noot complete  

the DDP 

featuires store  i will abonden it 

perprossing  handling
