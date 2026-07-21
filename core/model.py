import torch
import torch.nn as nn
import torch.nn.functional as F

class NanosncMIL(nn.Module):
    def __init__(self, config):
        super(NanosncMILV4, self).__init__()
        layers = config['layers']
        curr_dim = config['preprocess']['feature_dim']
        
        self.cnn = nn.Sequential(
            nn.Conv1d(curr_dim, layers['cnn_out_channels'], kernel_size=layers['cnn_kernel_size'], padding=layers['cnn_kernel_size'] // 2),
            nn.ReLU(),
            nn.BatchNorm1d(layers['cnn_out_channels'])
        )
        curr_dim = layers['cnn_out_channels']

        self.rnn = nn.LSTM(curr_dim, layers['lstm_hidden_dim'], 
                           num_layers=layers['lstm_layers'], 
                           batch_first=True, bidirectional=True)
        self.latent_dim = layers['lstm_hidden_dim'] * 2

        self.attention_V = nn.Sequential(
            nn.Linear(self.latent_dim, layers['fc_hidden_dim']),
            nn.Tanh()
        )
        self.attention_U = nn.Sequential(
            nn.Linear(self.latent_dim, layers['fc_hidden_dim']),
            nn.Sigmoid()
        )
        self.attention_weights = nn.Linear(layers['fc_hidden_dim'], 1)

        self.classifier = nn.Sequential(
            nn.Linear(self.latent_dim, layers['fc_hidden_dim']),
            nn.ReLU(),
            nn.Dropout(layers['dropout_rate']),
            nn.Linear(layers['fc_hidden_dim'], 1)
        )

    def forward(self, x, mask=None, return_read_probs=False):
        B, N, S, F_dim = x.shape
        x = x.view(B * N, S, F_dim) 

        x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        
        _, (h_n, _) = self.rnn(x)
        read_repr = torch.cat((h_n[-2,:,:], h_n[-1,:,:]), dim=1)

        read_repr = read_repr.view(B, N, -1)

        A_V = self.attention_V(read_repr)
        A_U = self.attention_U(read_repr)
        A = self.attention_weights(A_V * A_U)
        
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)
            A = A.masked_fill(~mask_expanded, float('-inf'))
        
        attn_weights = F.softmax(A, dim=1) 
        site_repr = torch.sum(attn_weights * read_repr, dim=1)

        logits = self.classifier(site_repr).squeeze(-1)
        
        if return_read_probs:
            read_logits = self.classifier(read_repr).squeeze(-1)
            return logits, read_logits

        return logits
