import os
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
import torch
import torch.utils.data as data
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True


class OAI_2D(data.Dataset):

    def __init__(
        self,
        csv_path: str,
        mode: str = "Train",
        image_size: int = 224,
        seed: int = 42,
        expect_grayscale: bool = True,
    ):
        self.csv_path = csv_path
        self.mode = mode
        self.image_size = image_size
        self.rng = np.random.RandomState(seed)
        self.expect_grayscale = expect_grayscale

        df = pd.read_csv(csv_path)

        
        if "crop_path_win" not in df.columns:
            raise ValueError("crop_path_win column not found in CSV")



        self.baseline_col = None
        if "baseline_kl" in df.columns:
            self.baseline_col = "baseline_kl"
        elif "BASELINE_KL" in df.columns:
            self.baseline_col = "BASELINE_KL"




        self.age_col = None
        if "age" in df.columns:
            self.age_col = "age"
        elif "AGE" in df.columns:
            self.age_col = "AGE"




        self.sex_col = None
        if "sex_male" in df.columns:
            self.sex_col = "sex_male"
        elif "SEX_MALE" in df.columns:
            self.sex_col = "SEX_MALE"
    


        self.bmi_col = None
        if "bmi" in df.columns:
            self.bmi_col = "bmi"
        elif "BMI" in df.columns:
            self.bmi_col = "BMI"



       
        df["crop_path_win"] = df["crop_path_win"].astype(str)
        required = ['id', 'knee', 'event_indicator', 'time_to_event_m',
                    self.baseline_col, self.age_col, self.sex_col, self.bmi_col]
        if None in required or any(c not in df for c in required):
            raise ValueError('Missing participant, outcome, or baseline clinical columns')
        numeric = df[required[2:]].to_numpy(dtype=float)
        if not np.isfinite(numeric).all() or not df.event_indicator.isin([0, 1]).all() or (df.time_to_event_m < 0).any():
            raise ValueError('Invalid/missing outcomes or clinical covariates; do not silently impute')
        if df[['id', 'knee']].isna().any().any() or df.duplicated(['id', 'knee']).any():
            raise ValueError('Missing or duplicate participant-knee identifiers')

        # Resolve image paths for both the original Windows setup and Colab/Linux.
        # In Colab, set OAI_IMAGE_ROOT to the folder that contains the cropped images.
        image_root = os.environ.get("OAI_IMAGE_ROOT", "").strip()

        def resolve_image_path(row):
            candidates = []

            win_path = str(row.get("crop_path_win", ""))
            if win_path:
                candidates.append(win_path)

            linux_path = str(row.get("crop_path", "")) if "crop_path" in row.index else ""
            if linux_path:
                candidates.append(linux_path)

            for candidate in candidates:
                if candidate and os.path.exists(candidate):
                    return candidate

            if image_root and win_path:
                normalized = win_path.replace("\\", "/")
                marker = "/yolo_cropped_png/"
                if marker in normalized:
                    rel = normalized.split(marker, 1)[1]
                else:
                    rel = normalized.split(":/", 1)[-1]
                    if "yolo_cropped_png/" in rel:
                        rel = rel.split("yolo_cropped_png/", 1)[1]

                remapped = os.path.join(image_root, *rel.split("/"))
                if os.path.exists(remapped):
                    return remapped

            return None

        df["resolved_image_path"] = df.apply(resolve_image_path, axis=1)
        missing_count = int(df["resolved_image_path"].isna().sum())
        if missing_count:
            raise FileNotFoundError(f'{csv_path}: {missing_count} unresolved images; refusing to change cohort or prediction order')
        df = df.reset_index(drop=True)

        if len(df) == 0:
            raise ValueError(
                "No valid image paths found. On Colab, set OAI_IMAGE_ROOT to the "
                "root folder of yolo_cropped_png before running the pipeline."
            )

        self.df = df


        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),  
        ])

        print(f"[OAI_2D] Loaded rows: {len(self.df)} from {csv_path}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = row["resolved_image_path"]

        
        img = Image.open(img_path)
        if self.expect_grayscale:
            img = img.convert("L")  
        else:
            img = img.convert("RGB") 

        img = self.transform(img)



        if ("event_indicator" in self.df.columns) and ("time_to_event_m" in self.df.columns):
            e = torch.tensor(float(row["event_indicator"]), dtype=torch.float32)
            t = torch.tensor(float(row["time_to_event_m"]), dtype=torch.float32)
            label = torch.tensor(int(e.item()), dtype=torch.long) 
        else:
            label = torch.tensor(0, dtype=torch.long)
            e = torch.tensor(0.0, dtype=torch.float32)
            t = torch.tensor(0.0, dtype=torch.float32)



        # baseline_KL
        if self.baseline_col is not None:
            bkl = torch.tensor(float(row[self.baseline_col]), dtype=torch.float32)
        else:
            bkl = torch.tensor(0.0, dtype=torch.float32)

        
        
        # age
        if self.age_col is not None:
            age = torch.tensor(float(row[self.age_col]), dtype=torch.float32)
        else:
            age = torch.tensor(0.0, dtype=torch.float32)



        # sex_male
        if self.sex_col is not None:
            sex_male = torch.tensor(float(row[self.sex_col]), dtype=torch.float32)
        else:
            sex_male = torch.tensor(0.0, dtype=torch.float32)



        # bmi
        if self.bmi_col is not None:
            bmi = torch.tensor(float(row[self.bmi_col]), dtype=torch.float32)
        else:
            bmi = torch.tensor(0.0, dtype=torch.float32)

        


        bkl = torch.nan_to_num(bkl, nan=0.0, posinf=0.0, neginf=0.0)
        age = torch.nan_to_num(age, nan=0.0, posinf=0.0, neginf=0.0)
        sex_male = torch.nan_to_num(sex_male, nan=0.0, posinf=0.0, neginf=0.0)
        bmi = torch.nan_to_num(bmi, nan=0.0, posinf=0.0, neginf=0.0)

        extra = {
            "baseline_kl": bkl,
            "age": age,
            "sex_male": sex_male,
            "bmi": bmi,
        }

        return img, label, e, t, extra

