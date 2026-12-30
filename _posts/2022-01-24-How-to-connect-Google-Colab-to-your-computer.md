---
title: "How to Connect Google Colab to a Local Runtime (Windows and Ubuntu)"
description: "Run Google Colab notebooks on your own computer's CPU or GPU: start Jupyter with the right allow_origin flags (or Colab's Docker image), then use Connect to local runtime. Updated for Jupyter Notebook 7."
last_modified_at: 2026-12-30
excerpt: "How to connect Colab to your local computer."

header:
  image: "../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/philipp-katzenberger.jpg"
  teaser: "../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/philipp-katzenberger.jpg"
  caption: "Without big data analytics, companies are blind and deaf, wandering out onto the web like deer on a freeway – By Geoffrey Moore"
  
---

Hello everyone, today I will explain how to connect your **Google Colab** to your local computer.  

When you are working on Google Colab sometimes you have  limitations such as memory, time, resources, etc. And if you don't want to pay for the resources upgrade then I will explain  how to use your pc as a host in Google Colab.

> **Quick answer.** Install Jupyter (`pip install notebook`), then start it so that it accepts connections from Colab:
>
> ```
> jupyter notebook --ServerApp.allow_origin='https://colab.research.google.com' --port=9090 --ServerApp.port_retries=0 --ServerApp.allow_credentials=True --no-browser
> ```
>
> Copy the `http://localhost:9090/?token=...` address it prints. In Colab, click the arrow next to **Connect**, choose **Connect to local runtime...**, paste the address and click **Connect**. Your notebook now runs on your own computer.
>
> *Updated December 2026. The `jupyter_http_over_ws` extension used in older guides (including the first version of this post) is no longer needed, and its `jupyter serverextension enable` step fails on Jupyter Notebook 7. The command above was checked with Notebook 7.7.*

Colab notebooks then run with your computer's CPU, GPU, memory and files, without Colab's session time limits. The Colab interface, sharing and saving to Drive keep working as usual.

## Introduction

![](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/colab.png)

**Colaboratory**, or **Colab,** is a hosted **Jupyter notebook** service requiring zero setup and providing free access to compute resources. It is a convenient and powerful way to share research.

Colab allows you to create, run, and share Jupyter notebooks without having to download or install anything. Integration with GitHub means that you can work entirely in the cloud.

There are two methods that I will consider that you can connect Google Colab with you computer:

- a) With **Windows** 
- b) With **Ubuntu** or **Windows with Ubuntu** 



# a)  Windows method



## Step 1: Install Anaconda

First you need to install anaconda at this [link](https://www.anaconda.com/products/individual) 

<img src="../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/1-16560224638542.jpg" style="zoom:80%;" />

## Step 2: Install environment

After you have installed Anaconda go to your terminal and let us create an environment called **colab**, but you can put the name that you like.

```
conda create -n colab python==3.10
```

```
conda activate colab 
```

then install Jupyter Notebook in it

```
conda install -c conda-forge notebook
```

(`pip install notebook` works too.) Older versions of this guide also installed `jupyter_http_over_ws` here. You do not need it any more: current Jupyter accepts Colab's connection with the flags in the next step.

If you want to control you environment on Anaconda you can install the kernel (optionally)

```
conda install ipykernel
```

```
python -m ipykernel install --user --name colab --display-name "Python (Colab)"
```

## Step 3: Start a local Jupyter server

then you can start a local Jupyter server

```
jupyter notebook --ServerApp.allow_origin='https://colab.research.google.com' --port=9090 --ServerApp.port_retries=0 --ServerApp.allow_credentials=True --no-browser
```

What the options do: `allow_origin` lets the Colab website talk to your Jupyter server, `port_retries=0` makes Jupyter stop with an error instead of silently picking another port if 9090 is busy, and `allow_credentials` lets Colab send its login cookie. The command is one line, so it works the same in the Windows Command Prompt, PowerShell and Linux terminals.

Once the server has started,  You’ll need a copy   initial backend URL used for authentication.

![image-20220626214527014](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220626214527014.png)

in my case I copy 

```
http://localhost:9090/?token=107b5b6de7b8fe5ada010e2ed066c9f6dafc1e567439263c
```

## Step 4: Open Google Colab

You open a new web browser and go to the following link

[https://colab.research.google.com/](https://colab.research.google.com/)

![image-20220626214927247](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220626214927247.png)



## Step 5: Connect to your local runtime

In Colab, click the small arrow next to the “Connect” button and select “Connect to local runtime...”. 

![image-20220626220136430](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220626220136430.png)



Enter the URL you just copied and click “Connect”:



![image-20220627004721530](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220627004721530.png)

That’s it! You now have the Colab research environment running on your local Jupyter server.

![image-20220626220756508](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220626220756508.png)

and finally you can type 

```
!dir 
```

to explorer your computer and work with your local files.

![](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/user.png)



## Reconnect to local runtime

Next time you want to connect to a local runtime, you only need to run steps 3 and 5 above.

Also you can automatize the method by creation a .bat file in notepad with the following code

```
echo Google Colab is startig!!
cmd "/c start chrome https://colab.research.google.com"
cmd "/c conda activate colab && jupyter notebook --ServerApp.allow_origin='https://colab.research.google.com' --port=9090 --ServerApp.port_retries=0 --ServerApp.allow_credentials=True --no-browser"
cmd /k
```

then you can just save as **colab_local.bat**

![image-20220629232726534](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220629232726534.png)



then you have your executable bat

![image-20220629233002657](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220629233002657.png)



when you click, will be open two windows, one is the google colab an the other the screen where you have to copy the localhost address.



![image-20220629233110422](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220629233110422.png)

and copy the last values in red and paste in your google colab .

**Uninstall**

If you dont need the enviroment you can delete by typing

```
conda remove -n colab --all
cd Desktop
del colab_local.bat
```



# b)  Ubuntu method

If you want to have a fully features of **Google Colab,** you may require the Unix support,  then I suggest install Ubuntu or use **Windows with ubuntu.**

### Step 1: Open Ubuntu or Windows Subsystem for Linux 

The first thing is have a Unix operative system like ubuntu or a Windows Subsystem for Linux 

 You can follow this tutorial [here](https://ruslanmv.com/blog/Python3-in-Windows-with-Ubuntu).

### Step 2: Open the bash terminal

Once you have ubuntu, you can go to your terminal and type 

```
bash
```

you will get something like

```
Microsoft Windows [Version 10.0.19044.1766]
(c) Microsoft Corporation. All rights reserved.

C:\Users\ruslanmv>bash
ruslanmv@pc:/mnt/c/Users/ruslanmv$

```

### Step 2: Update Local Package Manager

Start by updating the local package manager. Open a terminal window and enter the following:

```
sudo apt-get update
```

If your system doesn’t have **wget**, install it by entering:

```
sudo apt install wget
```

### Step 3: Download the Latest Version of Anaconda

At the time this article was written, the latest version of Anaconda is 2022.05. Check the [developer’s download page](https://www.anaconda.com/distribution/) to view the newest version.

<img src="../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/linux.png" style="zoom:80%;" />

Note the URL and use it to download the correct version.

Use **curl** to download the installer using your command terminal:

```
wget  https://repo.anaconda.com/archive/Anaconda3-2022.05-Linux-x86_64.sh
```

you will get something like

```
Saving to: ‘Anaconda3-2022.05-Linux-x86_64.sh’
Anaconda3-2022.05-Linux-x86_64.sh    100%[===================================================================>] 658.85M  12.1MB/s    in 48s
2022-06-26 23:03:36 (13.8 MB/s) - ‘Anaconda3-2022.05-Linux-x86_64.sh’ saved [690850711/690850711]
ruslanmv@pc:/mnt/c/Users/ruslanmv$
```



### Step 4: Run Anaconda Installation Script

The Anaconda installer is a **bash script**. To run the installation script, use the command:

```
bash Anaconda3-2022.05-Linux-x86_64.sh
```

A license agreement will appear. Use the **Enter** key to review the agreement.

![image-20220626230659384](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220626230659384.png)

At the bottom, type **yes** to agree to the terms.

The installer will prompt you to accept the default location, or install to a different location. Use the default path unless you have a specific need to change it. (You may cancel the installation here if needed.)

![image-20220626230923331](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220626230923331.png)

The installation will finish. After sucessful installation, the following will appear:

```
installation finished.
Do you wish the installer to initialize Anaconda3
by running conda init? [yes|no]
```

This determines if you want to use the **conda** command without changing the directory. Type **yes** and hit **enter**, unless you have a specific need to do otherwise.  t

In ordering to use conda from the terminal you should update the enviroment variables of your terminal by doing

```
nano ~/.bashrc
```

 then  add this path to your .bashrc file at the end, by using `CTRL+W`  and `CTRL+V`   and  paste the following line

```
export PATH=~/anaconda3/bin:$PATH
```

![image-20220626234554291](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220626234554291.png)

and then save the file

using `CTRL+S`  to save and `CTRL+X` to exit 

additionally if you are in the **WSL** **Windows** you should do  instead

```
nano ~/.bash_profile
```

you should add this path:

```
export PATH=~/anaconda3/bin:$PATH
```

then test

```
conda --version
```

```
ruslanmv@Blade:/mnt/c/Users/ruslanmv$ conda --version
conda 4.12.0
```

Wee need to initialize  the shell with

```
conda init bash
```

Once finished, activate the installation, that will automatically edit your `.bashrc`. (Reload)

```
source ~/.bashrc
```

Then we  need to close and restart your shell.

### Step 5:  Test Installation

Use the **conda** command to test the installation:

```
conda info
```

![](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/cond.png)



## Step 6. Create and Activate Anaconda Environments

Create a Python 3 Colab enviroment named **colab** by entering the following:

```
conda create -n colab python=3.11
```

Activate this environment:

```
conda activate colab
```

Install Jupyter Notebook in it:

```
conda install -c conda-forge notebook
```

Older versions of this guide also installed `google-colab` and `jupyter_http_over_ws` here; skip both. `jupyter_http_over_ws` is no longer needed, and `drive.mount()` from `google-colab` only works on Colab's own machines, not on a local runtime. To use Drive files locally, see [Mount your Google Drive on the local Colab](#mount-your-google-drive-on-the-local-colab) below.

## Step 7: Start a local Jupyter server

then you can start a local Jupyter server

```
jupyter notebook --ServerApp.allow_origin='https://colab.research.google.com' --port=9090 --ServerApp.port_retries=0 --ServerApp.allow_credentials=True --no-browser
```

Once the server has started,  You’ll need a copy   initial backend URL used for authentication.

![image-20220627004543072](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220627004543072.png)

in my case I copy 

```
http://localhost:9090/?token=b697dfb9809868c037d491dd5c4f72f5815977fd7d0057eb
```

## Step 8: Open Google Colab

You open a new web browser and go to the following link

[https://colab.research.google.com/](https://colab.research.google.com/)

if you want you use your cloud drive in Google Drive, you select **Google drive** and then click on **New Notebook**

![](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/new.png)

### Step 9: Connect to your local runtime

In Colab, click the small arrow next to the “Connect” button and select “Connect to local runtime...”. 

![image-20220626220136430](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220626220136430.png)



Enter the URL you just copied and click “Connect”:



![image-20220627004721530](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220627004721530.png)

That’s it! You now have the Colab research environment running on your local Jupyter server.

![image-20220626220756508](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220626220756508.png)



Let us check if we are on our  Windows Linux System from Google Colab.

The command “**uname -r**” shows the version of the Linux kernel that you're currently using. You'll now see which Linux kernel you're using

we  add new cell

```
!uname -r
```

![image-20220627005134357](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220627005134357.png)

Good we are in our **Windows system with Linux**. 



#  Mount your Google Drive on the local Colab

Now let us try to connect to our Google Drive.

There are different methods to  import data from local Colab , among them:

- Mount Google Drive to your Local PC 

- Get files from Google Drive using gdown

- Mound Google Drive using Jupyter Lab ([more ](https://github.com/jupyterlab/jupyterlab-google-drive))

- Mound Google Drive using APIs in GCP
  
  You can mount the drive but it cost by using the API.

I will use the simplest free methods 



## Mount Google Drive to your Local PC



Go to the [Google Drive downloads page](https://www.google.com/drive/download/) and click **Download Drive for desktop**.



<img src="../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220627181140531.png" alt="image-20220627181140531" style="zoom:50%;" />



Click Download Drive for desktop and  Once the program is done downloading, click on it to begin installing and follow the onscreen instructions.

![image-20220627181353315](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220627181353315.png)



When the app has finished installing, click Close.   Look for a window called **Sign in to Google Drive** and click on **Sign in with browser**. 

I click **Sign In**.



![image-20220627181654450](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220627181654450.png)

Type in your Gmail address, click **Next**, then type in your Gmail password, and then click **Next**. In the new page that appears confirming you downloaded the application from Google,



![image-20220627181734874](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220627181734874.png)

Then you can execute the icon of **Google Drive** from your Desktop,![image-20220627182422432](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220627182422432.png)

```
"C:\Program Files\Google\Drive File Stream\launch.bat"
```

And then you have your google drive



![image-20220627182329466](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220627182329466.png)





Now if you are in Windows, you can go to your terminal

and type the letter of your Google Drive unit, in my case is G

```
g:
```



```
Microsoft Windows [Version 10.0.19044.1766]
(c) Microsoft Corporation. All rights reserved.

C:\Users\ruslanmv>G:

G:\>
```

then you can enter to your Colab Diretory

```
cd  "My Drive\Colab Notebooks"
```



```
conda activate colab
```



then you can start a local Jupyter server

```
jupyter notebook --ServerApp.allow_origin='https://colab.research.google.com' --port=9090 --ServerApp.port_retries=0 --ServerApp.allow_credentials=True --no-browser
```

Once the server has started

![image-20220627184351998](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220627184351998.png)



You open a new web browser and go to the following link

https://colab.research.google.com/), you select **Google drive** and then click on **New Notebook**

![](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/new.png)



![image-20220627190107160](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/image-20220627190107160.png)

## Get files from Google Drive using gdown 

First, extract the ID of your desire file from google drive:

In your browser, navigate to drive.google.com.

[drive.google.com](drive.google.com)

Right-click on the file, and click "Get a shareable link"

[![Right click get shareable link](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/Z03bc-165628404565612.png)]()

Then extract the ID of file from URL:

[![enter image description here](../assets/images/posts/2022-01-24-How-to-connect-Google-Colab-to-your-computer/CY7wh.png)]()

Next, install the `gdown` package:

`!pip install gdown`

Finally, download the file using `gdown` and the intended ID (current versions take the ID or the full share link directly; the old `--id` option has been removed):

`!gdown <put-the-ID>`

For example:

```
!gdown 1-1wAx7b-USG0eQwIBVwVDUl3K1_1ReCt
```

The file must be shared as "Anyone with the link".



**Congratulations!** We have learned how to connect **Google Colab** with our local computer.

# Another option: Colab's Docker image

Google also publishes the same software environment that Colab uses as a Docker image. If you have Docker, this gives you Colab's preinstalled libraries without setting up Anaconda:

```
docker run -p 127.0.0.1:9000:8080 us-docker.pkg.dev/colab-images/public/cpu-runtime
```

For an NVIDIA GPU (with the NVIDIA drivers and container toolkit installed):

```
docker run --gpus=all -p 127.0.0.1:9000:8080 us-docker.pkg.dev/colab-images/public/runtime
```

It prints an address like `http://127.0.0.1:9000/?token=...`; connect to it from Colab exactly as in Step 5. Google notes that the image can have outdated dependencies, so use it for experiments, not production.

# Troubleshooting

- **Colab says it cannot connect.** Check that the Jupyter window is still running, that you copied the whole address including `?token=...`, and that the port in the address matches the one you started with.
- **"jupyter serverextension" not found.** You are following the old instructions. Skip that step: it is not needed with current Jupyter.
- **Port 9090 is already in use.** Start Jupyter with another port, for example `--port=8888`, and use that address in Colab.
- **The GPU is not used.** A local runtime uses your own Python environment, so install a GPU build of PyTorch or TensorFlow in the `colab` environment and check with `!nvidia-smi`.
- **Security.** A local runtime lets notebook code read, write and delete files on your computer. Only run notebooks you trust.

## Related tutorials

- [How to use Jupyter Notebook: tips, tricks and shortcuts](/blog/How-to-use-Jupyter-Notebook)
- [Create a simple Python environment](/blog/How-to-create-a-simple-python-environment)
- [Install Stable Diffusion models on Google Colab](/blog/How-to-install-Stable-Diffusion-Models-on-Google-Colab)
- [Convert a Hugging Face model to GGUF in Google Colab](/blog/How-to-convert-Models-to-GGUF-in-Google-Colab)

## FAQ

**Can I use my own GPU with Google Colab?**

Yes. Start a local runtime as shown above on a computer with a GPU, and install a GPU build of your deep learning library in that environment. Colab then runs your code on that GPU.

**Is jupyter_http_over_ws still needed?**

No. Current Jupyter accepts Colab's connection with the `--ServerApp.allow_origin='https://colab.research.google.com'` flag. With Jupyter Notebook 7, the old `jupyter serverextension enable` step fails.

**Should I use NotebookApp or ServerApp flags?**

`--ServerApp.*` for Jupyter Notebook 7 and later. The older `--NotebookApp.*` flags still work for now but print a warning that they have moved.

**Does drive.mount() work on a local runtime?**

No, it only works on Colab's hosted machines. Use Google Drive for desktop, as described above, or download files with `gdown`.

**Does a local runtime have Colab's time limits?**

No. The notebook runs on your computer for as long as the Jupyter server is running.
