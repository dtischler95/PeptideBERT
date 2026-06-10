from transformers import BertTokenizer
from data.dataset import PeptideBERTDataset


def check_data_loader_for_leakage(train_data_loader: PeptideBERTDataset or None,
                                  val_data_loader: PeptideBERTDataset or None,
                                  test_data_loader: PeptideBERTDataset or None,
                                  encoded_input: bool = False,
                                  ignore_leakage: bool = False):
    """
    Function that can be imported in other scripts to check for data leakage between the data loaders.
    Raises a ValueError if data leakage is detected.

    PeptideDataset is a class that inherits from the transformers useful Dataset class.

    Use decoded_input=True if the input is decoded like in whitelab's data case.

    :param train_data_loader: Training data loader
    :param val_data_loader: Validation data loader
    :param test_data_loader: Test data loader
    :param logger: Logger for logging
    :param encoded_input: If the input is decoded or not. Default is False.
    :param ignore_leakage: If the leakage should be ignored. Default is False.
    """
    if encoded_input:

        tokenizer = BertTokenizer.from_pretrained('Rostlab/prot_bert_bfd', do_lower_case=False)
        train_sequences = [''.join(tokenizer.decode(row, skip_special_tokens=True).split(' ')) for row in
                           train_data_loader.dataset.input_ids] if train_data_loader is not None else []
        val_sequences = [''.join(tokenizer.decode(row, skip_special_tokens=True).split(' ')) for row in
                         val_data_loader.dataset.input_ids] if val_data_loader is not None else []
        test_sequences = [''.join(tokenizer.decode(row, skip_special_tokens=True).split(' ')) for row in
                          test_data_loader.dataset.input_ids] if test_data_loader is not None else []

    else:
        train_sequences = [tuple(row) for row in train_data_loader.dataset.input_ids] if train_data_loader is not None else []
        val_sequences = [tuple(row) for row in val_data_loader.dataset.input_ids] if val_data_loader is not None else []
        test_sequences = [tuple(row) for row in test_data_loader.dataset.input_ids] if test_data_loader is not None else []

    train_val_leakage = set(train_sequences) & set(val_sequences)
    train_test_leakage = set(train_sequences) & set(test_sequences)
    val_test_leakage = set(val_sequences) & set(test_sequences)

    print(f"Number of Training Data Points: {len(train_sequences)}")
    print(f"Number of Validation Data Points: {len(val_sequences)}")
    print(f"Number of Test Data Points: {len(test_sequences)}\n")

    if len(train_test_leakage) or len(train_val_leakage) or len(val_test_leakage) > 0:
        print("\n-------------- Data Leakage Detected --------------\n")

        if len(train_val_leakage) > 0:
            print(f"Number of data Points leaked in Training and Validation Data: {len(train_val_leakage)}\n")
        if len(train_test_leakage) > 0:
            print(f"Number of data Points leaked in Training and Test Data: {len(train_test_leakage)}\n")
        if len(val_test_leakage) > 0:
            print(f"Number of data Points leaked in Validation and Test Data: {len(val_test_leakage)}\n")

        print("\n-------------- Data Leakage Detected --------------\n")
        if not ignore_leakage:
            raise ValueError("Data Leakage Detected! Please recheck your data preprocessing steps.")
    else:
        print("\n-------------- No Data Leakage Detected --------------\n")