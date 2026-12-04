import torch
import torch.nn as nn



class Normalize(nn.Module):
    def __init__(self, power=2):
        super(Normalize, self).__init__()
        self.power = power

    def forward(self, x):
        norm = x.pow(self.power).sum(1, keepdim=True).pow(1. / self.power)
        out = x.div(norm)
        return out


class Flatten(nn.Module):
    def __init__(self):
        super(Flatten, self).__init__()

    def forward(self, feat):
        return feat.view(feat.size(0), -1)


class OutputHead(nn.Module):
    def __init__(self, in_dim, n_hid=200, out_dim=1):
        super(OutputHead, self).__init__()

        self.out = nn.Sequential()
        self.out.add_module('Flatten', Flatten())
        self.out.add_module('LinearClassifier', nn.Linear(in_dim, n_hid))
        self.out.add_module('LinearClassifier2', nn.Linear(n_hid, out_dim))
        self.initilize()

        self.softmax = nn.Softmax(dim=1)

    def initilize(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.fill_(0.0)

    def forward(self, x):
        out = self.out(x)
        out = nn.functional.normalize(out, dim=1)
        return out


class DualHeadedProjection(nn.Module):
    def __init__(self, in_dim, n_hid=200, proj_dim=128):
        super(DualHeadedProjection, self).__init__()

        self.flatten = Flatten()
        self.emb = nn.Linear(in_dim, n_hid)
        self.hazard = nn.Linear(n_hid, 1)
        self.proj = nn.Linear(n_hid, proj_dim)

    def forward(self, x):
        x = self.emb(self.flatten(x))
        h = self.hazard(x)
        proj = torch.nn.functional.normalize(self.proj(x), dim=1)
        return h, proj



class FullModel(nn.Module):
    def __init__(self, image_embedding_model, head=None, feat_dim=1024, use_clinical=True):
        super(FullModel, self).__init__()
        self.image_embedding_model = image_embedding_model
        self.head = head

        self.use_clinical = use_clinical


        self.clinical_proj = nn.Linear(4, feat_dim, bias=False)

    def forward(self, input_image_variable, return_type='hazard_ratio', extra=None):

        assert return_type in ['hazard_ratio', 'features', 'proj', 'ca_pretrain'], \
            f'Expected return_type in [hazard_ratio, features, proj], got {return_type}'


        image_embedding = self.image_embedding_model(input_image_variable)


        if self.use_clinical and isinstance(extra, dict):
            def _get(name, default=0.0):
                x = extra.get(name, None)
                if torch.is_tensor(x):
                    x = x.to(image_embedding.device).float()
                else:
                    x = torch.tensor(default, device=image_embedding.device, dtype=torch.float32)
                if x.dim() == 0:
                    x = x.view(1, 1).repeat(image_embedding.size(0), 1) 
                if x.dim() == 1:
                    x = x.unsqueeze(1)  
                return x

            bkl = _get("baseline_kl", 0.0)
            age = _get("age", 0.0)
            sex = _get("sex_male", 0.0)
            bmi = _get("bmi", 0.0)


            clinical = torch.cat([bkl, age, sex, bmi], dim=1)   
            clinical = torch.nan_to_num(clinical, nan=0.0, posinf=0.0, neginf=0.0)



            clinical[:, 0] = torch.clamp(clinical[:, 0], 0.0, 4.0)
  
            clinical[:, 1] = torch.clamp(clinical[:, 1], 0.0, 120.0)

            clinical[:, 2] = torch.clamp(clinical[:, 2], 0.0, 1.0)

            clinical[:, 3] = torch.clamp(clinical[:, 3], 0.0, 100.0)

            image_embedding = image_embedding + self.clinical_proj(clinical)

        if return_type == 'features':
            return image_embedding

        if self.head is None:
            return image_embedding

        head_out = self.head(image_embedding)

        if return_type == 'ca_pretrain':
            if not isinstance(head_out, (tuple, list)) or len(head_out) != 2:
                raise ValueError('CA-TCL v2 requires the existing Dual head')
            return head_out[1], image_embedding

        if return_type == 'hazard_ratio':
            return head_out

        if isinstance(head_out, (tuple, list)) and len(head_out) == 2:
            return head_out[1]
        return head_out

